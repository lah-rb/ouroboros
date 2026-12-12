"""The effort line: reasoning is requested as an integer 0-100 (2026-12-04).

dev/effort_line/DESIGN.md. Ouroboros used to send named levels (low / medium /
high / xhigh) that each LLMVP format family read its own way — "low" turned
thinking OFF on eight gate families and meant SHALLOW thinking on four others.
Now a step states how much it wants on one line and LLMVP fits it to the
serving format's own settings.

Pinned here, in the order a request travels:

* the table (agent/effort.py) — LLMVP's fixed names, and that a bad value is
  refused rather than defaulted;
* the flows — every compiled step carries an integer in range, no level name
  survives, a turn step's effort sits where the runtime reads it, and the CUE
  schema itself refuses a level name or an out-of-range number;
* the runtime — an authored 0 reaches the effect (0 is a request, not an
  absence);
* the effect — `effort` goes on the wire for completions, session turns and
  vision; nothing is sent when nothing is asked;
* the record — the trace and history carry the effort, and replay of a row
  from before the line asks for the same thing.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from agent.effects.inference import InferenceEffect, InferenceError
from agent.effects.protocol import InferenceResult
from agent.effort import LEGACY_NAMES, coerce_effort
from agent.history.replay import _config
from agent.trace import build_inference_call

_REPO = Path(__file__).resolve().parent.parent

# ── the table ─────────────────────────────────────────────────────────


def test_the_legacy_names_are_llmvps_fixed_table():
    assert LEGACY_NAMES == {
        "none": 0,
        "low": 10,
        "medium": 50,
        "high": 75,
        "xhigh": 100,
        "max": 100,
    }


def test_the_restated_table_matches_llmvps_own_source():
    """agent/effort.py RESTATES LLMVP's table (Ouroboros imports nothing from
    LLMVP), so read LLMVP's definition from its source: an edit to either copy
    alone fails here instead of drifting the two directions apart."""
    import ast

    src = (_REPO / "llmvp" / "formats" / "effort.py").read_text()
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "LEGACY_NAMES" for t in node.targets
        ):
            assert ast.literal_eval(node.value) == LEGACY_NAMES
            return
    pytest.fail("LEGACY_NAMES not found in llmvp/formats/effort.py")


@pytest.mark.parametrize(
    "value, effort",
    [
        (0, 0),
        (75, 75),
        (100, 100),
        ("50", 50),
        (" high ", 75),
        ("LOW", 10),
        ("none", 0),
        ("max", 100),
        (None, None),
        ("", None),
    ],
)
def test_coerce_effort_reads_ints_digit_strings_and_names(value, effort):
    assert coerce_effort(value) == effort


@pytest.mark.parametrize("bad", [-1, 101, "150", "banana", True, 7.5, [75]])
def test_a_bad_effort_is_refused_not_defaulted(bad):
    """Serving the default instead of a pinned level is how levels went
    missing silently before; an unreadable effort is a bug at the call site."""
    with pytest.raises(ValueError):
        coerce_effort(bad)


# ── the flows ─────────────────────────────────────────────────────────


def _step_configs():
    """(flow, step, where, config) for every config in compiled.json."""
    raw = json.loads((_REPO / "flows" / "compiled.json").read_text())
    for fname, flow in raw.items():
        yield fname, "<defaults>", "defaults", (flow.get("defaults") or {}).get(
            "config"
        ) or {}
        for sname, step in (flow.get("steps") or {}).items():
            yield fname, sname, "step", step.get("config") or {}
            turn = step.get("turn") or {}
            yield fname, sname, "turn", turn.get("config") or {}


def test_compiled_flows_carry_integer_efforts_on_the_line():
    seen = []
    for fname, sname, where, cfg in _step_configs():
        assert "reasoning" not in cfg, f"{fname}.{sname} ({where}) still names a level"
        if "effort" in cfg:
            e = cfg["effort"]
            assert isinstance(e, int) and not isinstance(e, bool), (fname, sname, e)
            assert 0 <= e <= 100, (fname, sname, e)
            seen.append(e)
    # the migration produced the whole line, not one value
    assert {0, 10, 50, 75, 100} <= set(seen)


def test_a_turn_steps_effort_is_where_the_runtime_reads_it():
    """For a turn step the runtime merges flow defaults under turn.config and
    never reads the step's own config — a step-level effort there compiles
    and is inert (diagnose_issue's first fix, 19d61d2, shipped that way)."""
    raw = json.loads((_REPO / "flows" / "compiled.json").read_text())
    for fname, flow in raw.items():
        for sname, step in (flow.get("steps") or {}).items():
            if step.get("turn"):
                assert "effort" not in (
                    step.get("config") or {}
                ), f"{fname}.{sname}: effort on the step of a TURN step is never read"


def test_the_mechanical_steps_ask_for_no_thinking():
    """The judgment calls of the migration (dev/effort_line/questions/agent.md):
    a `low` chosen to mean "do not think" became 0. Pinned so a change to one
    is a decision, not drift. Five of them moved when the operator approved
    dev/effort_line/STEP_RECOMMENDATIONS.md (2026-12-04); they are pinned at
    their new values below."""
    raw = json.loads((_REPO / "flows" / "compiled.json").read_text())

    def effort(flow, step):
        s = raw[flow]["steps"][step]
        return ((s.get("turn") or {}).get("config") or s.get("config") or {}).get(
            "effort"
        )

    for flow, step in [
        ("consumer_session", "plan_interaction"),
        ("classify", "explore"),
        ("rewrite", "offer_context_menu"),
        ("interact", "offer_world_menu"),
        ("research", "summarize"),
    ]:
        assert effort(flow, step) == 0, (flow, step)
    # the low kept on the table's 10 (shallow thinking where offered)
    assert effort("research", "plan_queries") == 10
    # moved by STEP_RECOMMENDATIONS.md (2026-12-04)
    assert effort("run_session", "plan_interaction") == 10
    assert effort("project_ops", "declare_artifacts") == 10
    assert effort("quality_gate", "analyze_deps") == 10
    assert effort("set_env", "detect_tooling") == 50
    assert effort("ingest_workspace", "extract_architecture") == 50


_PROBE = """package ouroboros
probe_step: #StepDefinition & {{
	action: "inference"
	prompt_template: {{template: "x/y", context_keys: [], input_keys: []}}
	config: {field}
	resolver: {{type: "rule", rules: [{{condition: "true", transition: "done"}}]}}
}}
probe_turn: #Turn & {{
	response_shape: "prose"
	response: {{}}
	sections: []
	transitions: {{default: "a", no_answer: "b"}}
	config: {field}
}}
"""


@pytest.mark.skipif(shutil.which("cue") is None, reason="cue not on PATH")
@pytest.mark.parametrize(
    "field, ok",
    [
        ("effort: 0", True),
        ("effort: 75", True),
        ("effort: 100", True),
        ("effort: 101", False),
        ("effort: -1", False),
        ('effort: "75"', False),
        ('reasoning: "high"', False),
    ],
)
def test_the_cue_schema_types_effort_and_refuses_level_names(tmp_path, field, ok):
    probe = tmp_path / "probe.cue"
    probe.write_text(_PROBE.format(field=field))
    shared = sorted(str(p) for p in (_REPO / "flows" / "shared").glob("*.cue"))
    proc = subprocess.run(
        ["cue", "vet", "-c=false", *shared, str(probe)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert (proc.returncode == 0) is ok, proc.stderr[-2000:]


# ── the runtime ───────────────────────────────────────────────────────


class _Effects:
    def __init__(self):
        self.calls: list[dict] = []

    async def run_inference(self, prompt, config_overrides=None, **kw):
        self.calls.append(dict(config_overrides or {}))
        return InferenceResult(text='{"a": 1}', tokens_generated=3, finished=True)


@pytest.mark.asyncio
async def test_an_authored_zero_reaches_the_effect():
    """A legacy-path step authored with effort 0 must arrive as 0. A truth
    test (`if effort:`) would drop it and the server would serve its
    default_effort instead — thinking where the author asked for none."""
    from agent.loop import _load_flows
    from agent.models import FlowMeta, StepInput
    from agent.runtime import _execute_inference_action

    # catalog_drain's tag_papers: a legacy-path step (config, no turn) authored
    # at 0 (analyze_deps served here until it moved to 10 on 2026-12-04).
    flow = _load_flows(str(_REPO / "flows"))["catalog_drain"]
    step_def = flow.steps["tag_papers"]
    assert step_def.config.get("effort") == 0
    effects = _Effects()
    step_input = StepInput(
        context={"mission": {"objective": "x"}, "catalog_batch": []},
        params={},
        config=dict(step_def.config or {}),
        meta=FlowMeta(flow_name="catalog_drain", step_id="tag_papers"),
        effects=effects,
    )
    await _execute_inference_action(
        step_def,
        step_input,
        flow,
        inputs={},
        _step_name="tag_papers",
        effects=effects,
    )
    assert effects.calls and effects.calls[0].get("effort") == 0
    assert "reasoning" not in effects.calls[0]


# ── the effect ────────────────────────────────────────────────────────


async def _no_client():
    return object()


def _capture(eff: InferenceEffect, answer=None) -> list[dict]:
    """Record every request's variables; `answer(vars)` may return an error."""
    sent: list[dict] = []

    async def fake(client, body, **kw):
        req = dict(body["variables"]["request"])
        sent.append(req)
        err = answer(req) if answer else None
        if err:
            return InferenceResult(text="", tokens_generated=0, error=err)
        return InferenceResult(text="ok", tokens_generated=1, finished=True)

    eff._request_with_health_watchdog = fake  # type: ignore[method-assign]
    eff._get_client = _no_client  # type: ignore[method-assign]
    return sent


@pytest.mark.asyncio
async def test_the_effect_sends_effort_on_every_path(tmp_path):
    eff = InferenceEffect(endpoint="http://unused")
    sent = _capture(eff)
    img = tmp_path / "p.png"
    img.write_bytes(b"png")
    await eff.run_inference("a", {"effort": 75})
    await eff.session_turn("s1", "b", {"effort": 0})
    await eff.run_vision("c", str(img), effort=50)
    assert [r.get("effort") for r in sent] == [75, 0, 50]
    assert all("reasoning" not in r for r in sent)


@pytest.mark.asyncio
async def test_no_effort_sends_nothing_so_the_server_default_applies():
    eff = InferenceEffect(endpoint="http://unused")
    sent = _capture(eff)
    await eff.run_inference("a", {"temperature": 0.3})
    await eff.run_inference("b")
    await eff.session_turn("s1", "c", {"effort": None})
    assert all("effort" not in r and "reasoning" not in r for r in sent)


@pytest.mark.asyncio
async def test_a_legacy_name_in_a_config_goes_out_as_its_effort():
    """A dev script or an old row may still say reasoning "high": it is read
    through the fixed table, so the wire carries one form."""
    eff = InferenceEffect(endpoint="http://unused")
    sent = _capture(eff)
    await eff.run_inference("a", {"reasoning": "high"})
    await eff.session_turn("s1", "b", {"reasoning": "none"})
    assert [r.get("effort") for r in sent] == [75, 0]
    assert all("reasoning" not in r for r in sent)


@pytest.mark.asyncio
async def test_the_kill_switch_drops_effort(monkeypatch):
    monkeypatch.setenv("OURO_REASONING_OFF", "1")
    eff = InferenceEffect(endpoint="http://unused")
    sent = _capture(eff)
    await eff.run_inference("a", {"effort": 75})
    await eff.session_turn("s1", "b", {"effort": 0})
    assert all("effort" not in r and "reasoning" not in r for r in sent)


@pytest.mark.asyncio
async def test_a_bad_effort_fails_the_call_like_a_bad_temperature():
    # a local endpoint, so the vision path sends the image as a path
    eff = InferenceEffect(endpoint="http://localhost:8008/graphql")
    sent = _capture(eff)
    with pytest.raises(InferenceError):
        await eff.run_inference("a", {"effort": 150})
    with pytest.raises(InferenceError):
        await eff.run_vision("a", "/nonexistent.png", effort="banana")
    assert sent == []  # refused before anything went out


# ── the record ────────────────────────────────────────────────────────


def test_the_trace_records_the_effort_asked_for_including_zero():
    res = InferenceResult(text="r", tokens_generated=1)
    kw = dict(prompt="p", response_text="r", thinking="", wall_ms=1.0, purpose="x")
    assert build_inference_call(res, config_overrides={"effort": 0}, **kw).effort == 0
    assert build_inference_call(res, config_overrides={}, **kw).effort is None
    assert (
        build_inference_call(res, config_overrides={"reasoning": "high"}, **kw).effort
        == 75
    )


def test_replay_asks_what_the_turn_asked():
    assert _config({"effort": 0}, None, None, None) == {"effort": 0}
    # a row from before the effort line carries the level NAME (schema v<=2)
    assert _config({"reasoning": "high"}, None, None, None) == {"effort": 75}
    assert _config({"reasoning": "low"}, None, None, None) == {"effort": 10}
    assert _config({}, None, None, None) == {}
