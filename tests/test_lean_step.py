"""A flow step states the routing lean of a streamed model (agent/lean.py; the operator, 2026-12-25: "certain critical
steps stepping back a lean for confidence over speed"): from the step's config to the request, and from the reply to the
turn's row, a replay and the tier's record. The path is the effort's (test_effort_line.py).
"""

from __future__ import annotations

import asyncio
import json
import math
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent.effects.inference import InferenceEffect, InferenceError
from agent.effects.protocol import FailureKind, InferenceResult
from agent.history import reader
from agent.history.replay import _config
from agent.history.store import HistoryStore
from agent.lean import coerce_lean, lean_text, read_lean
from agent.trace import build_inference_call

_REPO = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("value", [0, 0.5, 2, "resident"])
def test_a_lean_goes_to_the_wire_and_to_a_row_and_comes_back(value):
    assert coerce_lean(value) == value
    assert read_lean(lean_text(coerce_lean(value))) == value
    json.dumps(coerce_lean(value), allow_nan=False)


@pytest.mark.parametrize("bad", [-1, "0.5", "exact", True, math.nan, math.inf, [1]])
def test_anything_else_is_refused_not_defaulted(bad):
    with pytest.raises(ValueError, match="a lean"):
        coerce_lean(bad)


# ── the flows ────────────────────────────────────────────────────────────────

_PROBE = """package ouroboros
probe_step: #StepDefinition & {
	action: "inference"
	prompt_template: {template: "x/y", context_keys: [], input_keys: []}
	config: {%s}
	resolver: {type: "rule", rules: [{condition: "true", transition: "done"}]}
}
probe_turn: #Turn & {
	response_shape: "prose"
	response: {}
	sections: []
	transitions: {default: "a", no_answer: "b"}
	config: {%s}
}
"""


def _vets(tmp_path, text) -> bool:
    probe = tmp_path / "probe.cue"
    probe.write_text(text)
    shared = sorted(str(p) for p in (_REPO / "flows" / "shared").glob("*.cue"))
    return (
        subprocess.run(
            ["cue", "vet", "-c=false", *shared, str(probe)],
            capture_output=True,
            timeout=120,
        ).returncode
        == 0
    )


@pytest.mark.skipif(shutil.which("cue") is None, reason="cue not on PATH")
@pytest.mark.parametrize(
    "field, ok",
    [
        ("lean: 0", True),
        ("lean: 0.5", True),
        ('lean: "resident"', True),
        ("lean: -1", False),
        ('lean: "exact"', False),
    ],
)
def test_the_schema_types_a_lean_on_a_step_and_on_a_turn(tmp_path, field, ok):
    assert _vets(tmp_path, _PROBE % (field, "")) is ok
    assert _vets(tmp_path, _PROBE % ("", field)) is ok


@pytest.mark.skipif(shutil.which("cue") is None, reason="cue not on PATH")
def test_a_lean_beside_a_turn_is_refused_where_nothing_would_read_it(tmp_path):
    step = """package ouroboros
probe: #StepDefinition & {
	action: "inference"
	turn: {response_shape: "prose", response: {}, sections: [], transitions: {default: "a", no_answer: "b"}, config: {%s}}
	config: {%s}
}
"""
    assert _vets(tmp_path, step % ("lean: 0", ""))
    assert not _vets(tmp_path, step % ("", "lean: 0"))


def test_no_shipped_flow_states_a_lean():
    """The operator, 2026-12-25: "I don't see a reason for code core to set it"."""
    flows = json.loads((_REPO / "flows" / "compiled.json").read_text())
    for name, flow in flows.items():
        configs = [(flow.get("defaults") or {}).get("config")]
        for step in (flow.get("steps") or {}).values():
            configs += [step.get("config"), (step.get("turn") or {}).get("config")]
        assert not any("lean" in (c or {}) for c in configs), name


# ── the runtime: both kinds of step ──────────────────────────────────────────


class _Effects:
    def __init__(self):
        self.calls: list[dict] = []

    async def run_inference(self, prompt, config_overrides=None, **kw):
        self.calls.append(dict(config_overrides or {}))
        return InferenceResult(text='{"a": 1}', tokens_generated=3, finished=True)


@pytest.mark.parametrize("lean", [0, "resident"])
def test_a_template_steps_lean_reaches_the_effect(lean):
    from agent.loop import _load_flows
    from agent.models import FlowMeta, StepInput
    from agent.runtime import _execute_inference_action

    flow = _load_flows(str(_REPO / "flows"))["catalog_drain"]
    step = flow.steps["tag_papers"]
    effects = _Effects()
    given = StepInput(
        context={"mission": {"objective": "x"}, "catalog_batch": []},
        params={},
        config={**step.config, "lean": lean},
        meta=FlowMeta(flow_name="catalog_drain", step_id="tag_papers"),
        effects=effects,
    )
    asyncio.run(
        _execute_inference_action(
            step, given, flow, inputs={}, _step_name="tag_papers", effects=effects
        )
    )
    assert effects.calls[0]["lean"] == lean


def test_a_turn_steps_lean_is_read_with_its_sampling_keys():
    """The turn path builds its overrides from the same keys (agent/runtime.py)."""
    import inspect

    from agent import runtime

    assert "lean" in runtime._SAMPLING_KEYS
    source = inspect.getsource(runtime)
    assert "merged_config[k] for k in _SAMPLING_KEYS if k in merged_config" in source


# ── the effect: the request and the reply ────────────────────────────────────


class _Http:
    def __init__(self, data):
        self.data, self.sent = data, []

    async def post(self, url, json=None, **kw):
        self.sent.append(json)
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: self.data)


def _effect(data) -> tuple[InferenceEffect, _Http]:
    eff, http = InferenceEffect(endpoint="http://unused"), _Http(data)

    async def client():
        return http

    eff._get_client = client  # type: ignore[method-assign]
    return eff, http


def _reply(key, **more):
    return {"data": {key: {"text": "ok", "tokensGenerated": 1, **more}}}


def _asked(http) -> list:
    """The request variables of what was generated (the watchdog polls health on the same client)."""
    return [b["variables"]["request"] for b in http.sent if b.get("variables")]


def test_the_request_carries_the_lean_and_the_result_the_one_served():
    eff, http = _effect(_reply("completion", lean="resident"))
    got = asyncio.run(eff.run_inference("a", {"lean": 0.5}))
    assert got.lean == "resident" and _asked(http)[-1]["lean"] == 0.5
    eff, http = _effect(_reply("sessionCompletion", lean=0.0))
    got = asyncio.run(eff.session_turn("s", "a", {"lean": 0}))
    assert got.lean == 0.0 and _asked(http)[-1]["lean"] == 0.0
    eff, http = _effect(_reply("completion"))
    got = asyncio.run(eff.run_inference("a", {"temperature": 0.3}))
    assert got.lean is None and "lean" not in _asked(http)[-1]


def test_a_bad_lean_fails_the_call_before_it_is_sent():
    eff, http = _effect(_reply("completion"))
    with pytest.raises(InferenceError, match="a lean"):
        asyncio.run(eff.run_inference("a", {"lean": "0.5"}))
    assert not http.sent


def test_a_lean_the_config_does_not_allow_is_a_refusal_no_retry_cures():
    kind = FailureKind.from_code("LEAN_REFUSED")
    assert kind is FailureKind.LEAN_REFUSED
    assert not kind.retried and not kind.server_side


# ── the record ───────────────────────────────────────────────────────────────


def _call(lean, asked=None):
    return build_inference_call(
        InferenceResult(text="r", tokens_generated=3, lean=lean),
        prompt="p",
        response_text="r",
        thinking="",
        wall_ms=1.0,
        config_overrides=None if asked is None else {"lean": asked},
        purpose="step_inference",
    )


def _history(tmp_path, *calls) -> str:
    (tmp_path / ".agent").mkdir(parents=True, exist_ok=True)
    store = HistoryStore(str(tmp_path), "m1", "full")
    for c in calls:
        store.ingest(c)
    asyncio.run(store.close("completed"))
    return str(tmp_path / ".agent")


def test_a_turns_row_says_the_lean_served_and_the_one_asked_for(tmp_path):
    agent_dir = _history(
        tmp_path,
        _call(0.5),
        _call(0.0, 0),
        _call("resident", "resident"),
        _call(None, 0),
    )
    rows = reader.load_turns(agent_dir)
    # the last: a model that is not streamed, asked for its own routing
    assert [r.get("lean") for r in rows] == ["0.5", "0", "resident", None]
    assert [r.get("lean_requested") or "" for r in rows] == ["", "0", "resident", "0"]
    # a replay asks for what the turn asked for, never for what the server chose
    asked = [_config(r, None, None, None).get("lean") for r in rows]
    assert asked == [None, 0.0, "resident", 0.0]


def test_the_tiers_row_counts_an_arms_turns_by_lean(tmp_path):
    from agent.tier.runner import ArmResult, _leans

    calls = [_call(0.5) for _ in range(3)] + [_call(0.0, 0), _call(None)]
    _history(tmp_path, *calls)
    assert _leans(tmp_path) == {"0.5": 3, "0": 1}
    assert ArmResult("a", "completed", leans=_leans(tmp_path)).leans == {"0.5": 3, "0": 1}  # fmt: skip


def test_a_history_that_cannot_be_read_costs_the_count_not_the_row(tmp_path, capsys):
    from agent.tier.runner import _leans

    assert _leans(tmp_path) == {}
    day = tmp_path / ".agent" / "history" / "turns" / "run=r"
    day.mkdir(parents=True)
    (day / "x.parquet").write_text("not one")
    assert _leans(tmp_path) == {}
    assert "leans are unreadable" in capsys.readouterr().err


def test_show_tokens_says_the_leans_of_the_record():
    from agent.history.token_view import _leans

    header = {
        "lean": 0.0,
        "cached_leans": [{"tokens": 9, "lean": 1.0}, {"tokens": 2, "lean": None}],
    }
    assert _leans(header) == ["routing lean 0.0  ·  cached cells: 9 at 1.0 · 2 at ?"]
    assert _leans({"lean": None, "cached_leans": None}) == [] == _leans({})
