"""run_session writes a file as a pick and a following turn, never by heredoc.

Operator, 2026-12-14: "I would split the menu and the file. As is it is not
conforming to the intent of the menu shape anyway." In ops the operator brief
had the model create files with one shell_command (`cat > file <<'EOF' … EOF`),
so plan_interaction's reply could be a whole script, and the menu could not
take a reply limit. Now the menu's write_file names the file (a pick with a
short argument), compose_file (a code turn in the same session) gives its
text, and execute_interaction writes it through effects.write_file: the
task container on the tb and swe sessions (adapters/tb/container_effects.py).

Pins: the walk through the compiled flow and the runtime (same session, the
menu's limit, the text uncapped, the picked file's format); what is written
and what is refused (no block, a block for another file, a text cut at the
server's window); the write as a recorded turn (liveness, the close question,
the repetition checks, the history the next plan turn reads, the transcript);
the container route.
"""

from __future__ import annotations

import io
import tarfile
from types import SimpleNamespace

import pytest

from agent.actions.interactive_actions import (
    _STUCK_IDENTICAL_RUNS,
    action_close_interactive_session,
    action_send_interaction,
)
from agent.effects.mock import MockEffects
from agent.formatters import format_last_turn, format_session_history
from agent.languages import fence_for_ext
from agent.models import FlowMeta, StepInput
from agent.resolvers.rule import resolve_rule
from tests.conftest import compiled_flow

_SH = "```sh\n# === FILE: run.sh ===\necho hi\n```\n"


def _si(effects, **context) -> StepInput:
    return StepInput(
        context=context,
        params={},
        meta=FlowMeta(flow_name="run_session", step_id="execute_interaction"),
        effects=effects,
    )


def _write_ctx(reply: str, path: str = "run.sh", history=None, **kw) -> dict:
    """execute_interaction's context after a write_file pick and its
    compose_file turn."""
    ctx = {
        "mcp_connection_id": "c1",
        "mcp_session_id": "s1",
        "session_history": list(history or []),
        "planned_action": "write_file",
        "planned_action_arg": path,
        "inference_response": reply,
    }
    ctx.update(kw)
    return ctx


def _next_step(out) -> str:
    """Where execute_interaction's compiled resolver sends this result."""
    step = compiled_flow("run_session")["steps"]["execute_interaction"]
    return resolve_rule(step["resolver"], out, {}, {})


# ── the walk through the compiled flow and the runtime ────────────────


async def _run_session(fx):
    from agent.actions.registry import build_action_registry
    from agent.runtime import execute_flow
    from tests.conftest import load_compiled_flow

    return await execute_flow(
        flow_def=load_compiled_flow("run_session"),
        inputs={
            "execution_persona": "Write run.sh that prints hi, then run it.",
            "working_directory": ".",
        },
        action_registry=build_action_registry(),
        effects=fx,
        max_steps=40,
    )


@pytest.mark.asyncio
async def test_a_write_file_pick_takes_its_text_from_the_next_turn_and_writes_it():
    fx = MockEffects(
        inference_responses=[
            '{"choice": "write_file", "path": "run.sh"}',
            _SH,
            '{"choice": "close", "reason": "done"}',
            '{"choice": "close", "reason": "done"}',
        ]
    )
    result = await _run_session(fx)

    assert result.steps_executed[:5] == [
        "start_session",
        "plan_interaction",
        "compose_file",
        "execute_interaction",
        "plan_interaction",
    ]
    assert fx._files["run.sh"] == "echo hi\n"
    # the text never went to the terminal
    sent = [
        c.args for c in fx.calls_to("mcp_call_tool") if c.args["tool"] == "send_input"
    ]
    assert sent == []
    # every turn ran in the one session
    sessions = {c.args["session_id"] for c in fx.calls_to("session_inference")}
    assert len(sessions) == 1
    plan, compose, plan_after = fx._mock_sessions[sessions.pop()][:3]
    # the menu states its reply limit; the file's text is never capped
    assert plan["config"]["max_tokens"] == 8192
    assert "max_tokens" not in compose["config"]
    # the text turn is a code turn about the picked file, in its format
    assert "=== CODE EDITOR ===" in compose["prompt"]
    assert "`run.sh`" in compose["prompt"]
    assert f"```{fence_for_ext('sh')}\n" in compose["prompt"]
    # the next plan turn hears the write, not the text again
    assert "run.sh" in plan_after["prompt"]
    assert "echo hi" not in plan_after["prompt"]


@pytest.mark.asyncio
async def test_a_json_pick_gets_the_json_file_envelope():
    """The envelope takes the picked file's format (value_text →
    target_file_path → the renderer's _target_extension): a JSON file has no
    room for the `# === FILE:` comment marker."""
    from agent.runtime import _get_turn_renderer

    fx = MockEffects(
        inference_responses=[
            '{"choice": "write_file", "path": "conf/settings.json"}',
            '```json\n{"a": 1}\n```\n',
            '{"choice": "close"}',
            '{"choice": "close"}',
        ]
    )
    await _run_session(fx)

    compose = next(iter(fx._mock_sessions.values()))[1]
    assert _get_turn_renderer()._render_json_file_envelope() in compose["prompt"]
    assert fx._files["conf/settings.json"] == '{"a": 1}\n'


class _Numbered(MockEffects):
    """MockEffects whose session turns carry ids, as LLMVP's do, so a turn
    can be taken back."""

    _turns = 0

    async def session_inference(self, session_id, prompt, config_overrides=None):
        result = await super().session_inference(session_id, prompt, config_overrides)
        self._turns += 1
        result.session_turn_id = self._turns
        return result


@pytest.mark.asyncio
async def test_an_empty_text_turn_is_taken_back_refused_and_the_session_goes_on():
    """No text after the pick (every attempt empty): each empty attempt is
    taken back before the retry, nothing is written, the refusal is the
    turn's output, and the session goes on at the menu, as for every choice
    the framework does not carry out."""
    fx = _Numbered(
        inference_responses=[
            '{"choice": "write_file", "path": "run.sh"}',
            *[""] * 4,  # compose_file: retries 3
            '{"choice": "close"}',
            '{"choice": "close"}',
        ]
    )
    result = await _run_session(fx)

    assert result.steps_executed[1:5] == [
        "plan_interaction",
        "compose_file",
        "execute_interaction",
        "plan_interaction",
    ]
    assert fx._files == {}
    rewound = [c.args["turn_id"] for c in fx.calls_to("rewind_inference_session_turn")]
    assert rewound == [2, 3, 4]
    write = next(
        e for e in result.context["session_history"] if e["action"] == "write_file"
    )
    assert (write["input"], write["status"]) == ("run.sh", "refused")


# ── what is written, and what is refused ─────────────────────────────


@pytest.mark.asyncio
async def test_the_picked_files_block_is_written_and_recorded_as_the_turn():
    fx = MockEffects()
    history = [{"turn": 0, "status": "settled", "child_running": True}]
    out = await action_send_interaction(_si(fx, **_write_ctx(_SH, history=history)))

    assert fx._files == {"run.sh": "echo hi\n"}
    assert fx.calls_to("mcp_call_tool") == []
    entry = out.context_updates["session_history"][-1]
    assert entry["action"] == "write_file"
    assert entry["input"] == "run.sh"
    assert entry["content"] == "echo hi\n"
    assert entry["status"] == "written"
    # a write leaves the terminal as it was: the program still runs
    assert entry["child_running"] is True
    assert _next_step(out) == "plan_interaction"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reply, truncated",
    [
        ("", False),
        ("I would write a script that prints hi.", False),
        ("```sh\n# === FILE: other.sh ===\necho hi\n```\n", False),
        ("```sh\n# === FILE: run.sh ===\necho hi\n", True),
    ],
    ids=["empty", "prose", "another-file", "cut"],
)
async def test_nothing_is_written_without_a_whole_block_for_the_picked_file(
    reply, truncated
):
    """A refusal: nothing written, the reason recorded as the turn's output,
    and the session goes on (as for every choice the framework does not carry
    out). Prose is never the file, a block for another file is not the
    picked one's, and a text cut at the server's window is never written."""
    fx = MockEffects()
    out = await action_send_interaction(
        _si(fx, **_write_ctx(reply, inference_truncated=truncated))
    )

    assert fx._files == {}
    assert out.result["refused"] is True
    entry = out.context_updates["session_history"][-1]
    assert (entry["action"], entry["input"], entry["status"]) == (
        "write_file",
        "run.sh",
        "refused",
    )
    if "other.sh" in reply:
        assert "other.sh" in entry["output"]
    assert _next_step(out) == "plan_interaction"


@pytest.mark.asyncio
async def test_a_block_for_another_file_beside_the_picked_one_is_not_written():
    reply = _SH + "```sh\n# === FILE: other.sh ===\nrm -rf data\n```\n"
    fx = MockEffects()
    out = await action_send_interaction(_si(fx, **_write_ctx(reply)))

    assert fx._files == {"run.sh": "echo hi\n"}
    assert "other.sh" in out.context_updates["session_history"][-1]["output"]


@pytest.mark.asyncio
async def test_a_failed_write_is_the_turns_outcome_and_the_session_goes_on():
    class _Refusing(MockEffects):
        async def write_file(self, path, content):
            from agent.effects.protocol import WriteResult

            return WriteResult(success=False, path=path, error="read-only file system")

    out = await action_send_interaction(_si(_Refusing(), **_write_ctx(_SH)))
    entry = out.context_updates["session_history"][-1]
    assert entry["status"] == "error"
    assert "read-only file system" in entry["output"]
    assert _next_step(out) == "plan_interaction"


@pytest.mark.asyncio
async def test_a_write_answers_a_pending_close_question_with_keep_going():
    out = await action_send_interaction(
        _si(MockEffects(), **_write_ctx(_SH, close_question_pending=True))
    )
    assert out.context_updates["close_question_pending"] is False


# ── repetition: the same write again is a repeat, new text is progress ──


def _writes(content_by_turn: list[str]) -> list[dict]:
    return [
        {
            "turn": i,
            "action": "write_file",
            "input": "run.sh",
            "content": text,
            "output": f"[wrote {len(text)} bytes to run.sh]",
            "status": "written",
        }
        for i, text in enumerate(content_by_turn)
    ]


@pytest.mark.asyncio
async def test_the_same_file_written_again_and_again_is_stuck():
    history = _writes(["echo hi\n"] * _STUCK_IDENTICAL_RUNS)
    fx = MockEffects()
    out = await action_send_interaction(_si(fx, **_write_ctx(_SH, history=history)))
    assert out.result["stuck_detected"] is True
    assert fx._files == {}


@pytest.mark.asyncio
async def test_new_text_for_the_same_file_is_progress_not_a_repeat():
    """Same path, same length, other text: the outcome line reads the same,
    so only the text tells the turns apart."""
    history = _writes([f"echo h{i}\n" for i in range(_STUCK_IDENTICAL_RUNS)])
    fx = MockEffects()
    out = await action_send_interaction(_si(fx, **_write_ctx(_SH, history=history)))
    assert out.result["stuck_detected"] is False
    assert fx._files == {"run.sh": "echo hi\n"}


@pytest.mark.asyncio
async def test_an_alternation_of_the_same_two_writes_is_an_orbit():
    a = "```sh\n# === FILE: run.sh ===\necho a\n```\n"
    texts = ["echo a\n", "echo b\n"] * _STUCK_IDENTICAL_RUNS
    history = _writes(texts)
    for e in history:
        e["output"] = "[wrote 7 bytes to run.sh]"
    out = await action_send_interaction(
        _si(MockEffects(), **_write_ctx(a, history=history))
    )
    assert out.result["stuck_detected"] is True


# ── what the next plan turn and the transcript read ──────────────────

_WRITTEN = {
    "turn": 3,
    "action": "write_file",
    "input": "run.sh",
    "content": "echo hi\nSECRET_BODY_LINE\n",
    "output": "[wrote 24 bytes to run.sh]",
    "status": "written",
}


def test_the_plan_turn_names_the_written_file_never_its_text():
    """The text is the model's own previous reply in the session; the history
    names the file and the outcome, and does not frame it as a command."""
    shell = {"turn": 2, "action": "shell_command", "input": "ls", "output": "a"}
    history = [shell, _WRITTEN]
    last = format_last_turn({"source": history}, {})
    shown = format_session_history({"source": history}, {})
    for text in (last, shown):
        assert "run.sh" in text and "[wrote 24 bytes to run.sh]" in text
        assert "SECRET_BODY_LINE" not in text
        assert "$ run.sh" not in text and "command `run.sh`" not in text
    # the shell turn keeps its framing
    assert "$ ls" in shown
    assert format_last_turn({"source": [shell]}, {}) != format_last_turn(
        {"source": [dict(shell, action="write_file")]}, {}
    )


@pytest.mark.asyncio
async def test_the_transcript_shows_what_was_written():
    """The judges read the session's transcript: a written file's text is in
    it, as a heredoc's command put it there."""
    out = await action_close_interactive_session(
        StepInput(
            context={"session_history": [_WRITTEN]},
            params={"keep_inference_session": True},
            meta=FlowMeta(flow_name="run_session", step_id="close_session"),
            effects=MockEffects(),
        )
    )
    transcript = out.context_updates["terminal_output"]
    assert "SECRET_BODY_LINE" in transcript
    assert "[wrote 24 bytes to run.sh]" in transcript


# ── the container route (tb, swe) ────────────────────────────────────


class _Container:
    """The docker-py surface ContainerEffects.write_file uses."""

    name = "task"

    def __init__(self) -> None:
        self.archives: list[tuple[str, bytes]] = []

    def exec_run(self, cmd, workdir=None, user="", demux=True):
        return SimpleNamespace(exit_code=1, output=(b"", b""))

    def put_archive(self, path, data):
        self.archives.append((path, data))
        return True


@pytest.mark.asyncio
async def test_on_a_container_session_the_file_lands_in_the_container(tmp_path):
    from adapters.tb.container_effects import ContainerEffects

    pty = tmp_path / "pty"
    pty.mkdir()
    container = _Container()
    fx = ContainerEffects(
        container=container,
        container_workdir="/app",
        host_working_directory=str(tmp_path),
        host_pty_scratch=str(pty),
    )
    out = await action_send_interaction(_si(fx, **_write_ctx(_SH)))

    assert out.context_updates["session_history"][-1]["status"] == "written"
    [(directory, data)] = container.archives
    with tarfile.open(fileobj=io.BytesIO(data)) as tf:
        [member] = tf.getmembers()
        body = tf.extractfile(member).read()
    assert (directory, member.name, body) == ("/app", "run.sh", b"echo hi\n")
    assert not (tmp_path / "run.sh").exists()
