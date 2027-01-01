"""The documentation a product shipped, as the polish gate reads and shows it.

THE INCIDENT. qwen3.8's open polish arm (tier_20261220-225153, five polish
loops on a text adventure, 2026-12-21/22). format_project_docs read the scan
manifest, whose value for a file is its SIGNATURE, and a markdown file's
signature is its heading outline: the brief author was told "The
documentation that shipped with it — this, and only this, is what the user
will be allowed to read" over `# Ashen Hollow / ## Run / ## Commands /
## Files`, and not one of the 190 consumer turns carried the README at all.
Every discoverability complaint was judged against no manual, so the only
remedies were on-screen instructions, repeated every combat turn.
"""

from __future__ import annotations

from typing import Any

import pytest

from agent.effects.mock import MockEffects
from agent.models import FlowMeta, StepInput
from tests._admission_script import then_admitted
from tests.conftest import blanks

# The arm's README, as it shipped (the workspace's README.md, unchanged since
# 2026-12-20 23:29).
README = """# Ashen Hollow

Ashen Hollow is a text adventure game for the command line.

## Run

```bash
python main.py
```

## Commands

The game reads free-text commands from the prompt. Supported command groups:

- Movement — `go north`, `go south`, `go east`, `go west`
- Inventory — `take`, `drop`, `use`, `examine`, `equip`
- Conversation — `talk`
- Combat — `attack`, `flee`
- Utilities — `look`, `status`, `help`, `save`, `load`, `restart`, `quit`

## Files

- Reads `world.json` for world data (rooms, items, monsters, NPCs).
- Writes and reads `save.json` to save and load game state.
"""

# A line of the README's body: no heading outline carries it.
README_BODY_LINE = "- Combat — `attack`, `flee`"


def _workspace(**extra: str) -> MockEffects:
    return MockEffects(
        files={
            "README.md": README,
            "main.py": "def main():\n    pass\n",
            "notes.md": "# Design notes\nnot for the user\n",
            ".venv/lib/pkg/README.md": "# a dependency's readme\n",
            **extra,
        }
    )


async def _act(action, effects: Any, context: dict | None = None):
    return await action(
        StepInput(
            context=dict(context or {}),
            params={"root": "."},
            effects=effects,
            meta=FlowMeta(flow_name="polish_gate", step_id="x"),
        )
    )


async def _gathered(effects: MockEffects) -> dict:
    """What the gate's first two steps publish: the scan's manifest and the
    shipped documentation."""
    from agent.actions.polish_actions import action_read_shipped_docs
    from agent.actions.refinement_actions import action_scan_project

    scan = await _act(action_scan_project, effects)
    docs = await _act(action_read_shipped_docs, effects)
    return {**scan.context_updates, **docs.context_updates}


def _render(step_name: str, accumulator: dict, inputs: dict | None = None) -> str:
    """A polish_gate step's prompt rendered from the compiled step: its
    context filter, its pre_compute chain, then the template."""
    from agent.loader import PromptRenderer, run_pre_compute
    from agent.runtime import _build_step_input
    from tests.conftest import REPO_ROOT, load_compiled_flow

    flow = load_compiled_flow("polish_gate")
    step = flow.steps[step_name]
    si = _build_step_input(step, step_name, flow, accumulator, inputs or {})
    namespaces = blanks(input=inputs or {}, context=si.context)
    namespaces["context"].update(run_pre_compute(step.pre_compute, namespaces))
    return PromptRenderer(str(REPO_ROOT / "prompts")).render(
        step.prompt_template.template, namespaces
    )


# ── A: the docs' text, not their signature ────────────────────────────


@pytest.mark.asyncio
async def test_the_shipped_docs_are_read_whole_and_only_the_users_docs():
    from agent.actions.polish_actions import action_read_shipped_docs

    fx = _workspace(**{"HELP.txt": "Type help.\n", "docs/guide.md": "# Guide\n"})
    out = await _act(action_read_shipped_docs, fx)
    docs = out.context_updates["shipped_docs"]
    # a README first, top level before nested; a .txt doc counts (the scan
    # never reads one); design notes and a dependency's README do not
    assert list(docs) == ["README.md", "HELP.txt", "docs/guide.md"]
    assert docs["README.md"] == README


@pytest.mark.asyncio
async def test_a_doc_past_the_read_limit_is_named_with_its_size_not_read():
    from agent.actions.polish_actions import action_read_shipped_docs
    from agent.actions.refinement_actions import _MAX_FILE_SIZE

    big = "x" * (_MAX_FILE_SIZE + 1)
    out = await _act(action_read_shipped_docs, _workspace(**{"MANUAL.txt": big}))
    note = out.context_updates["shipped_docs"]["MANUAL.txt"]
    assert f"{_MAX_FILE_SIZE + 1:,}" in note and "x" * 100 not in note


@pytest.mark.asyncio
async def test_the_brief_writer_reads_the_readme_text_not_its_headings():
    """The incident: the brief writer's docs section held the README's
    heading outline (the manifest signature), never a command."""
    accumulator = await _gathered(_workspace())
    assert README_BODY_LINE not in str(accumulator["project_manifest"]["README.md"])
    prompt = _render(
        "write_brief", accumulator, {"architecture_run_command": "python main.py"}
    )
    assert README_BODY_LINE in prompt
    assert "not for the user" not in prompt


# ── B: the consumer is given the docs, beside the orientation ─────────

AUTHORED = (
    "---ORIENTATION---\nYou were given a text adventure. It starts at its "
    "title screen.\n---END ORIENTATION---\n"
    "---QUESTIONNAIRE---\n1. What confused you first?\n---END QUESTIONNAIRE---\n"
)


@pytest.mark.asyncio
async def test_the_consumer_is_given_the_readme_verbatim_in_its_charter():
    """From the split through the gate's input map to the seed the consumer's
    session opens with. Operator, 2026-12-22: a model cannot credibly play a
    user who would rather figure a product out than read its manual."""
    from agent.actions.interactive_actions import action_start_interactive_session
    from agent.actions.polish_actions import action_split_consumer_brief
    from agent.formatters import format_project_docs
    from agent.loader import resolve_mapping
    from agent.runtime import _build_step_input
    from tests.conftest import load_compiled_flow

    fx = _workspace()
    acc = await _gathered(fx)
    acc["inference_response"] = AUTHORED
    gate = load_compiled_flow("polish_gate")
    split = await action_split_consumer_brief(
        _build_step_input(gate.steps["split_brief"], "split_brief", gate, acc, {})
    )
    acc.update(split.context_updates)

    run = gate.steps["consumer_run"]
    session_inputs = resolve_mapping(
        run.input_map,
        {"input": {"working_directory": "."}, "context": acc, "meta": {}},
    )
    session = load_compiled_flow(run.flow)
    start = session.steps[session.entry]
    params = resolve_mapping(
        start.params, {"input": session_inputs, "context": {}, "meta": {}}
    )
    fx._state["mcp_tool_responses"] = {"create_session": {"session_id": "pty"}}
    out = await action_start_interactive_session(
        StepInput(params=params, context={}, effects=fx)
    )
    seed = "\n".join(out.context_updates["session_injections"])

    assert "You were given a text adventure." in seed
    assert README_BODY_LINE in seed
    # the brief writer's text, from the same formatter
    shown = format_project_docs({"source": acc["shipped_docs"]}, {})
    assert shown in seed and shown in _render("write_brief", acc)
    assert "What confused you first?" not in seed


# ── D: triage knows the documentation ─────────────────────────────────


def _triage_accumulator(shipped_docs: dict) -> dict:
    findings = (
        '{"findings": [{"description": "the game never says how to fight", '
        '"class": "functional"}]}'
    )
    return {
        "polish_findings": findings,
        "terminal_output": "[Turn 1] (send_input)\n  > hit rat\nI don't understand.",
        "questionnaire_answers": [
            {"question": "Was it clear what to type?", "answer": "No."}
        ],
        "experience_summary": "I guessed at commands.",
        "shipped_docs": shipped_docs,
        "project_manifest": {},
    }


@pytest.mark.asyncio
async def test_triage_is_given_the_docs_the_person_was_given():
    """The same formatter over the same shipped_docs as the brief author and
    the consumer's charter: a discoverability complaint is checked against
    the text the person had."""
    from agent.formatters import format_project_docs

    docs = (await _gathered(_workspace()))["shipped_docs"]
    prompt = _render("triage_findings", _triage_accumulator(docs))
    assert format_project_docs({"source": docs}, {}) in prompt
    assert README_BODY_LINE in prompt


def _route(raw: str):
    from agent.actions.polish_actions import action_route_polish_findings

    import asyncio

    return asyncio.run(
        action_route_polish_findings(
            StepInput(context={"inference_response": raw}, params={})
        )
    )


def _mission():
    from agent.persistence.models import MissionConfig, MissionState

    return MissionState(
        objective="build a thing",
        config=MissionConfig(working_directory="/tmp/x", top_phase="polish"),
    )


def _harvest(mission, triaged) -> None:
    import asyncio

    from agent.actions.polish_actions import action_harvest_polish_findings

    asyncio.run(
        then_admitted(action_harvest_polish_findings)(
            StepInput(
                context={"mission": mission, "triaged_findings": triaged}, params={}
            )
        )
    )


_DOCS_FINDING = {
    "description": "the first encounter points once to `help`, which lists `attack`",
    "class": "functional",
    "route": "docs",
    "pass_criteria": "The player meets a monster; the scene says once that "
    "`help` lists the commands, and `help` names `attack`.",
}


def test_a_docs_finding_becomes_a_goal_marked_as_a_documentation_remedy():
    import json

    from agent.persistence.models import DOCS_REMEDY_MARKER

    routed = _route(json.dumps({"findings": [_DOCS_FINDING]}))
    assert routed.result["docs"] == 1
    (entry,) = routed.context_updates["triaged_findings"]
    assert entry["route"] == "docs"
    m = _mission()
    _harvest(m, [entry])
    (goal,) = m.goals
    assert goal.type == "functional" and goal.docs_remedy
    assert goal.pass_criteria == _DOCS_FINDING["pass_criteria"]
    assert DOCS_REMEDY_MARKER in goal.statement()


def test_a_re_reported_goal_takes_the_remedy_of_the_new_triage():
    """The consumer re-reported what the goal passed as program behaviour;
    this session's triage found the docs already answer it."""
    m = _mission()
    _harvest(m, [{**_DOCS_FINDING, "route": "fix"}])
    (goal,) = m.goals
    assert not goal.docs_remedy
    goal.status = "complete"
    _harvest(m, [_DOCS_FINDING])
    assert goal.status == "incomplete" and goal.docs_remedy


def test_a_quality_finding_routed_docs_stays_a_quality_goal():
    m = _mission()
    _harvest(m, [{**_DOCS_FINDING, "class": "quality"}])
    (goal,) = m.goals
    assert goal.type == "quality" and not goal.docs_remedy


# ── E1: an almost-JSON triage reply is repaired or asked for again ────

_LOOP3 = "fixtures/llm_json/qwen38_polish_triage_loop3_20261221.txt"


def _loop3_reply() -> str:
    from pathlib import Path

    return (Path(__file__).parent / _LOOP3).read_text()


def _route_with(raw: str, **context):
    import asyncio

    from agent.actions.polish_actions import action_route_polish_findings

    return asyncio.run(
        action_route_polish_findings(
            StepInput(context={"inference_response": raw, **context}, params={})
        )
    )


_REPORTED = '{"findings": [{"description": "x", "class": "functional"}]}'


def test_loop_3s_reply_routes_all_five_findings():
    """The arm's recorded reply: five findings routed to design with good
    pass descriptions, in JSON that opened `"findings': [`. Read as
    written, then as json_repair reads it, it gave nothing and one
    flattened finding; the harvest filed the blind complaints untriaged,
    without pass descriptions, and loops 4 and 5 found the topic problem
    again."""
    out = _route_with(_loop3_reply(), polish_findings=_REPORTED)
    routed = out.context_updates["triaged_findings"]
    assert len(routed) == 5 and out.result["reask"] is False
    assert {f["route"] for f in routed} == {"design"}
    assert all(f["pass_criteria"] for f in routed)
    assert out.context_updates["triage_failure"] == ""


def test_a_comma_before_a_closing_bracket_is_repaired():
    raw = '{"findings": [{"description": "a", "class": "quality", "route": "fix"},]}'
    out = _route_with(raw)
    assert [f["description"] for f in out.context_updates["triaged_findings"]] == ["a"]


def test_an_unreadable_reply_is_asked_for_again_then_reported():
    first = _route_with('Let me think. ```json\n{"findings": [\n```')
    assert first.result["reask"] is True
    assert "not valid JSON" in first.context_updates["triage_note"]
    assert first.context_updates["triage_failure"] == ""
    second = _route_with(
        "still no json", triage_attempts=first.context_updates["triage_attempts"]
    )
    assert second.result["reask"] is False
    assert second.context_updates["triage_note"] == ""
    assert "not valid JSON" in second.context_updates["triage_failure"]


def test_json_without_a_findings_list_is_not_nothing_found():
    out = _route_with('{"verdict": "all good"}', polish_findings='{"findings": []}')
    assert out.result["reask"] is True
    assert '"findings" list' in out.context_updates["triage_note"]


def test_routing_none_of_the_reported_findings_is_not_nothing_found():
    out = _route_with('{"findings": []}', polish_findings=_REPORTED)
    assert out.result["reask"] is True
    assert "none of the 1 findings" in out.context_updates["triage_note"]
    nothing = _route_with('{"findings": []}', polish_findings='{"findings": []}')
    assert nothing.result["reask"] is False
    assert nothing.context_updates["triage_failure"] == ""


def test_the_gate_asks_triage_again_with_what_was_wrong():
    from agent.resolvers.rule import resolve_rule
    from tests.conftest import StubStepOutput, compiled_flow

    resolver = compiled_flow("polish_gate")["steps"]["route_findings"]["resolver"]
    assert resolve_rule(resolver, StubStepOutput({"reask": True}), {}, {}) == (
        "triage_findings"
    )
    assert resolve_rule(resolver, StubStepOutput({"reask": False}), {}, {}) == (
        "gate_done"
    )
    note = "it is not valid JSON (the fault)"
    asked = _render("triage_findings", {**_triage_accumulator({}), "triage_note": note})
    assert note in asked
    assert note not in _render("triage_findings", _triage_accumulator({}))


# ── E2: no functional goal without a pass description ─────────────────


@pytest.mark.parametrize(
    "control",
    [
        "mission_control",
        "mission_control_contracted",
        "mission_control_integrated",
        "mission_control_swarm",
    ],
)
def test_a_failed_triage_reaches_the_harvest_and_files_nothing(control):
    """Through the gate's returns and the control flow's dispatch and
    harvest steps as compiled: the harvest sees triage_failure and files
    none of conclude's complaints, where the untriaged fallback filed them
    all without pass descriptions."""
    import asyncio

    from agent.actions.polish_actions import action_harvest_polish_findings
    from agent.runtime import _build_step_input
    from tests.conftest import compiled_flow, load_compiled_flow

    first = _route_with("no json", polish_findings=_REPORTED)
    second = _route_with(
        "no json",
        polish_findings=_REPORTED,
        triage_attempts=first.context_updates["triage_attempts"],
    )
    gate_context = {"polish_findings": _REPORTED, **second.context_updates}
    returned = {
        name: gate_context.get(spec["from"].removeprefix("context."))
        for name, spec in compiled_flow("polish_gate")["returns"].items()
    }
    returned["subflow_error"] = ""  # the runtime's, for a gate that ran
    flow = load_compiled_flow(control)
    published = {k: returned[k] for k in flow.steps["dispatch_polish_gate"].publishes}
    m = _mission()
    step = flow.steps["harvest_polish_findings"]
    out = asyncio.run(
        then_admitted(action_harvest_polish_findings)(
            _build_step_input(
                step, "harvest_polish_findings", flow, {"mission": m, **published}, {}
            )
        )
    )
    assert out.result["triage_failed"] is True
    assert not m.goals
    assert "not valid JSON" in m.notes[0].content


# ── E3: an empty answer in the consumer's session is asked again ──────


class _Session:
    """Session effects: scripted turns, and the rewinds asked for."""

    def __init__(self, *texts: str) -> None:
        self.texts = list(texts)
        self.calls: list[tuple] = []

    async def session_inference(self, session_id, prompt, config_overrides=None):
        from agent.effects.protocol import InferenceResult

        turn = 60 + len(self.calls)
        self.calls.append(("turn", session_id, prompt))
        text = self.texts.pop(0)
        return InferenceResult(
            text=text,
            tokens_generated=603,
            generated_tokens=603,
            reasoning_tokens=603 if not text else 200,
            finished=True,
            session_turn_id=turn,
            end_reason="completed",
        )

    async def rewind_inference_session_turn(self, session_id, turn_id):
        self.calls.append(("rewind", session_id, turn_id))
        return {"ok": True, "reason": "rolled_back"}

    async def run_inference(self, prompt, config_overrides=None, **_):
        raise AssertionError("a consumer-session step ran stateless")

    async def emit_trace(self, ev):
        pass


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "step, context, publishes",
    [
        ("summarize_experience", {}, "experience_summary"),
        (
            "ask_question",
            {"question_current": "Was it clear what you had on you?"},
            "inference_response",
        ),
    ],
)
async def test_an_answer_that_never_came_is_taken_back_and_asked_again(
    step, context, publishes
):
    """Loop 2 of qwen3.8's open polish arm (2026-12-21): the reflection
    generated 603 tokens, all reasoning, and ended on the model's own stop
    token inside its unclosed think. The step took the empty answer as the
    reflection, handed it to conclude and triage, and left the failed turn
    in the consumer's session."""
    from agent.runtime import _build_step_input, _execute_inference_action
    from tests.conftest import load_compiled_flow

    flow = load_compiled_flow("polish_gate")
    fx = _Session("", "I felt it was over too soon.")
    acc = {"inference_session_id": "sess-8cb5", **context}
    out = await _execute_inference_action(
        flow.steps[step],
        _build_step_input(flow.steps[step], step, flow, acc, {}),
        flow,
        {},
        fx,
        _step_name=step,
    )
    assert [c[0] for c in fx.calls] == ["turn", "rewind", "turn"]
    assert fx.calls[1] == ("rewind", "sess-8cb5", 60)
    assert out.context_updates[publishes] == "I felt it was over too soon."
    if context:
        assert context["question_current"] in fx.calls[0][2]
