"""Agent side of llmvp's rewindSessionTurn.

Every failed session turn used to stay in the session's context — an empty
retry, a refused write, a truncated turn — and the next turn stacked on top of
it. The server can now take the LAST turn back by id (one level of undo); the
agent uses it (a) before a turn retry when the step opts in
(#Turn.rewind_on_retry) and (b) in the structural session walk before moving
past a file turn that left nothing usable. Both are best-effort: a turn
without an id, or a rewind the server refuses or never answers, leaves the
flow exactly as it was.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from agent.effects.protocol import InferenceResult
from agent.models import FlowDefinition, FlowMeta, StepInput, TurnDefinition
from agent.runtime import _execute_turn_inference


def _turn(rewind: bool) -> TurnDefinition:
    return TurnDefinition.model_validate(
        {
            "response_shape": "prose",
            "sections": [
                {"type": "instruction", "literal": "write it", "required": True}
            ],
            "transitions": {"default": "done", "no_answer": "failed"},
            "response": {},
            "retries": 2,
            "rewind_on_retry": rewind,
        }
    )


class SessionEffects:
    def __init__(self, results: list[InferenceResult]) -> None:
        self.results = list(results)
        self.calls: list[tuple] = []

    async def session_inference(self, session_id, prompt, config_overrides=None):
        self.calls.append(("turn", session_id))
        return self.results.pop(0)

    async def rewind_inference_session_turn(self, session_id, turn_id):
        self.calls.append(("rewind", session_id, turn_id))
        return {"ok": True, "reason": "rolled_back"}

    async def emit_trace(self, ev):
        pass


async def _run(turn: TurnDefinition, effects: SessionEffects):
    step = {"action": "inference", "description": "t", "turn": turn.model_dump()}
    flow = FlowDefinition.model_validate(
        {
            "flow": "t",
            "steps": {
                "s": step,
                "done": {
                    "action": "noop",
                    "description": "",
                    "terminal": True,
                    "status": "success",
                },
                "failed": {
                    "action": "noop",
                    "description": "",
                    "terminal": True,
                    "status": "failed",
                },
            },
            "entry": "s",
        }
    )
    step_input = StepInput(
        task="t",
        context={"inference_session_id": "sess-1"},
        config={},
        params={},
        meta=FlowMeta(flow_name="t", step_id="s"),
        effects=None,
        turn=turn,
    )
    return await _execute_turn_inference(
        step_def=flow.steps["s"],
        step_input=step_input,
        flow_def=flow,
        inputs={},
        effects=effects,
    )


def _r(text: str, turn_id: int | None) -> InferenceResult:
    return InferenceResult(
        text=text,
        tokens_generated=len(text),
        session_turn_id=turn_id,
    )


@pytest.mark.asyncio
async def test_a_retry_rewinds_the_failed_attempt_first():
    fx = SessionEffects([_r("", 5), _r("the file", 6)])
    out = await _run(_turn(rewind=True), fx)
    assert fx.calls == [("turn", "sess-1"), ("rewind", "sess-1", 5), ("turn", "sess-1")]
    assert out.context_updates["inference_session_turn_id"] == 6


@pytest.mark.asyncio
async def test_rewind_is_opt_in():
    fx = SessionEffects([_r("", 5), _r("the file", 6)])
    await _run(_turn(rewind=False), fx)
    assert [c[0] for c in fx.calls] == ["turn", "turn"]


@pytest.mark.asyncio
async def test_a_turn_without_an_id_just_retries():
    fx = SessionEffects([_r("", None), _r("the file", None)])
    await _run(_turn(rewind=True), fx)
    assert [c[0] for c in fx.calls] == ["turn", "turn"]


# ── the session walk ──────────────────────────────────────────────────


def _step_input(ctx: dict[str, Any], effects: Any) -> StepInput:
    return StepInput(
        task="t",
        context=ctx,
        config={},
        params={},
        meta=FlowMeta(flow_name="build_structure_session", step_id="x"),
        effects=effects,
    )


@pytest.mark.asyncio
async def test_walk_rewinds_an_unusable_committed_turn():
    from agent.actions.session_structural_actions import action_rewind_session_turn

    fx = SessionEffects([])
    ctx = {
        "structural_session_id": "sess-9",
        "inference_session_turn_id": 12,
        "current_file": "engine.py",
    }
    out = await action_rewind_session_turn(_step_input(ctx, fx))
    assert fx.calls == [("rewind", "sess-9", 12)]
    assert out.result["rewound"] is True


@pytest.mark.asyncio
async def test_a_truncated_turn_is_recorded_for_the_manifest():
    from agent.actions.session_structural_actions import action_write_session_file

    ctx = {
        "current_file": "engine.py",
        "inference_response": "no code here",
        "inference_truncated": True,
    }
    out = await action_write_session_file(_step_input(ctx, SimpleNamespace()))
    assert out.result["write_success"] is False
    assert out.context_updates["session_truncated_files"] == ["engine.py"]


@pytest.mark.asyncio
async def test_the_manifest_reports_truncation_instead_of_hardcoding_false():
    from agent.actions.session_structural_actions import action_session_next_file

    ctx = {
        "mission": SimpleNamespace(architecture=None),
        "pending_files": [],
        "session_files_written": ["models.py"],
        "session_truncated_files": ["engine.py"],
    }
    out = await action_session_next_file(_step_input(ctx, None))
    manifest = out.context_updates["batch_manifest"]
    assert manifest["truncated"] is True
    assert manifest["truncated_files"] == ["engine.py"]


# ── the agent's client of rewindSessionTurn ──────────────────────────
#
# The tests above use a double's rewind_inference_session_turn; the ones below
# run the real InferenceEffect.rewind_session_turn and the LocalEffects routing
# under it (tests/test_llmvp_failure_kinds_e2e.py runs it against LLMVP's own
# app). A wrong field, variable or host there fails every rewind "best
# effort" and silently, and each retry stacks on the failed turn again.


class _Answer:
    def __init__(self, payload: dict) -> None:
        self._payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return self._payload


class _RecordingClient:
    """The HTTP client: records each POST, answers each with ``payload`` (or
    raises it, when it is an exception)."""

    def __init__(self, payload) -> None:
        self.payload = payload
        self.posts: list[tuple[dict, dict]] = []

    async def post(self, url, json=None, **kw):
        self.posts.append((json, kw))
        if isinstance(self.payload, Exception):
            raise self.payload
        return _Answer(self.payload)


def _client(payload) -> tuple[Any, _RecordingClient]:
    from agent.effects.inference import InferenceEffect

    fx = InferenceEffect(endpoint="http://unused")
    fx._client = client = _RecordingClient(payload)
    return fx, client


@pytest.mark.asyncio
async def test_the_rewind_is_bounded_like_the_clients_other_control_requests():
    """It ran with no timeout and no watchdog covers it: a server that took the
    request and never answered held the turn's retry forever."""
    fx, client = _client({"data": {"health": {}}})
    await fx.rewind_session_turn("sess-1", 5)
    await fx.cache_health()
    (_, rewind_kw), (_, health_kw) = client.posts
    assert rewind_kw.get("timeout") is not None, "the rewind request is unbounded"
    assert rewind_kw["timeout"] == health_kw["timeout"]


@pytest.mark.asyncio
async def test_the_rewind_sends_the_turn_and_reads_the_answer():
    fx, client = _client(
        {
            "data": {
                "rewindSessionTurn": {
                    "ok": True,
                    "reason": "rolled_back",
                    "turnCount": 3,
                    "tokens": 1234,
                }
            }
        }
    )
    out = await fx.rewind_session_turn("sess-1", 5)
    assert client.posts[0][0]["variables"] == {"sessionId": "sess-1", "turnId": 5}
    assert out == {"ok": True, "reason": "rolled_back", "turn_count": 3, "tokens": 1234}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer",
    [
        {"errors": [{"message": "Session sess-1 not found"}]},
        ConnectionError("refused"),
    ],
    ids=["graphql-error", "transport-error"],
)
async def test_a_failed_rewind_is_a_not_ok_answer_never_an_exception(answer):
    fx, _ = _client(answer)
    out = await fx.rewind_session_turn("sess-1", 5)
    assert out["ok"] is False and out["reason"]


@pytest.mark.asyncio
async def test_a_session_is_rewound_on_the_server_that_holds_it(tmp_path):
    """A session opened on a routed lane lives on that lane's server; its
    rewind must go there too, not to the mission's default server."""
    from agent.effects.local import LocalEffects

    fx = LocalEffects(
        working_directory=str(tmp_path),
        llmvp_endpoint="http://localhost:1/graphql",
        llmvp_domains={"curate": {"endpoint": "http://localhost:2/graphql"}},
        history_mode="off",
    )
    asked: list[tuple[str, str, int]] = []
    for domain in ("", "curate"):
        client = fx._get_inference(domain)

        async def start_session(config, from_snapshot=None, _d=domain):
            return f"sess-{_d or 'default'}"

        async def rewind_session_turn(session_id, turn_id, _d=domain):
            asked.append((_d, session_id, turn_id))
            return {"ok": True, "reason": "rolled_back"}

        client.start_session = start_session
        client.rewind_session_turn = rewind_session_turn

    routed = await fx.start_inference_session({}, domain="curate")
    local = await fx.start_inference_session({})
    await fx.rewind_inference_session_turn(routed, 7)
    await fx.rewind_inference_session_turn(local, 8)
    assert asked == [("curate", "sess-curate", 7), ("", "sess-default", 8)]
