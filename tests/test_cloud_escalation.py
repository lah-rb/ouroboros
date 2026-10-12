"""agent/actions/cloud_escalation.py: the code_core boss call for pipeline actions, and the pipeline's
read-only reader, with a provider-limit latch, a daily cap and per-purpose accounting (operator, 2026-10-12).
"""

from __future__ import annotations

import asyncio
import json

from agent.actions import cloud_escalation as ce
from agent.effects.mock import MockEffects


def _run(fx, **kw):
    return asyncio.run(
        ce.escalate(
            fx, "judge this", purpose="screen", daily_cap=kw.pop("cap", 5), **kw
        )
    )


def test_a_call_goes_to_the_boss_model_and_is_counted():
    fx = MockEffects(inference_responses=["FIT: yes"])
    out = _run(fx)
    assert out.ok and out.text == "FIT: yes" and not out.limited
    call = [c for c in fx.calls if c.method == "run_inference"][0]
    assert call.args["config_overrides"]["model"] == "boss-sonnet"
    st = json.loads(fx._files[ce.STATE_PATH])
    assert sum(st["calls"]["screen"].values()) == 1


def test_a_limit_in_the_reply_is_not_a_verdict_and_latches_the_purpose():
    fx = MockEffects(
        inference_responses=["You've hit your usage limit. Resets at 5pm.", "FIT: yes"]
    )
    out = _run(fx)
    assert not out.ok and out.limited
    again = _run(fx)  # inside the cooldown: no call at all
    assert again.limited and again.skipped.startswith("latched")
    assert len([c for c in fx.calls if c.method == "run_inference"]) == 1
    # another purpose is not latched by this one
    other = asyncio.run(ce.escalate(fx, "x", purpose="cut_plan", daily_cap=5))
    assert other.ok


def test_a_long_answer_that_mentions_a_rate_limit_is_still_an_answer():
    body = (
        "FIT: no\nREASON: a thesis on API rate limit design for web services. "
        + "x" * 700
    )
    fx = MockEffects(inference_responses=[body])
    assert _run(fx).ok


def test_the_daily_cap_stops_calls():
    fx = MockEffects(inference_responses=["a", "b", "c"])
    assert _run(fx, cap=2).ok and _run(fx, cap=2).ok
    third = _run(fx, cap=2)
    assert third.limited and "daily cap" in third.skipped


# ── the reader: `claude -p` with read-only tools ──────────────────────

from agent.effects.protocol import CommandResult  # noqa: E402


def _reader(fx, stdout: str, *, timed_out: bool = False, rc: int = 0, cap: int = 5):
    ran = []

    async def run_command(command, working_dir=None, timeout=30):
        ran.append((command, working_dir, timeout))
        return CommandResult(
            return_code=rc,
            stdout=stdout,
            stderr="",
            command="claude",
            timed_out=timed_out,
        )

    fx.run_command = run_command
    out = asyncio.run(ce.escalate_agent(fx, "Read brief.md", purpose="cut", daily_cap=cap, working_dir="/ws",
                                        max_turns=30, timeout_s=900))  # fmt: skip
    return out, ran


def _cli(result: str, subtype: str = "success", **kw) -> str:
    return json.dumps({"type": "result", "subtype": subtype, "is_error": subtype != "success", "result": result,
                       "num_turns": 7, "usage": {"input_tokens": 3, "cache_read_input_tokens": 9000,
                                                 "cache_creation_input_tokens": 1000, "output_tokens": 800}, **kw})  # fmt: skip


def test_the_reader_runs_read_only_in_the_workspace_and_is_counted():
    fx = MockEffects()
    out, ran = _reader(fx, _cli('{"verdict": "cut"}'))
    assert (
        out.ok
        and out.text == '{"verdict": "cut"}'
        and (out.tokens_in, out.tokens_out) == (10003, 800)
    )
    cmd, wd, timeout = ran[0]
    assert wd == "/ws" and timeout == 900 and cmd[1:3] == ["-p", "Read brief.md"]
    assert (
        cmd[cmd.index("--tools") + 1] == "Read,Grep,Glob"
    )  # no Bash, no Write, no Edit
    assert (
        cmd[cmd.index("--permission-mode") + 1] == "dontAsk"
        and "--strict-mcp-config" in cmd
    )
    assert (
        cmd[cmd.index("--max-turns") + 1] == "30" and "--no-session-persistence" in cmd
    )
    st = json.loads(fx._files[ce.STATE_PATH])
    assert sum(st["calls"]["cut"].values()) == 1 and sum(
        st["tokens"]["cut"].values(), []
    ) == [10003, 800]


def test_a_reader_that_ends_without_an_answer_is_not_ok():
    for stdout, kw in ((_cli("", subtype="error_max_turns"), {}), ("", {"timed_out": True}),
                       ("Traceback ...", {"rc": 1})):  # fmt: skip
        out, _ = _reader(MockEffects(), stdout, **kw)
        assert not out.ok and not out.limited and out.error, (stdout, kw)


def test_a_limited_reader_latches_the_purpose_and_the_cap_holds():
    fx = MockEffects()
    out, _ = _reader(fx, _cli("You've hit your usage limit · resets 5pm"))
    assert not out.ok and out.limited
    out, ran = _reader(fx, _cli("never sent"))
    assert out.limited and out.skipped.startswith("latched") and not ran
    out, ran = _reader(MockEffects(), _cli("x"), cap=0)
    assert out.limited and "daily cap" in out.skipped and not ran
