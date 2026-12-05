"""A boss (remote) entry receives the request's effort (operator ruling A7, 2026-12-04).

dev/effort_line/QUESTIONS.md A7: "We probably should have a boss_reference.yaml that covers setting boss
configs properly including reasoning levels. We should take the Alt here and map claude 5.5's levels on to
the 0-100 line." Until then claude_cli sent one FIXED `--effort` name from its entry, and the agent dropped
every effort on a model-override step, so escalate's do_consult (effort 100) never reached the boss.

Pinned here: Claude's points on the line (low 10, medium 50, high 75, xhigh 90, max 100, all thinking, so 0
serves low; ties go higher) resolved through THE resolver (formats/effort.resolve_effort); `--effort` on the
CLI command per request; `default_effort` on the entry; the DEPRECATED fixed `effort:` string still read
through the legacy table, with a warning; the GraphQL remote route threading it and reporting the point
served; boss_reference.yaml documenting every field.

openai_compat (operator 2026-12-04: "Yes accept it the same way OpenAI API accepts a reasoning level and plot
the levels on our line as a part of the shim"): OpenAI's levels on the line (none 0, minimal 5, low 10,
medium 50, high 75, xhigh 100), cut to the entry's `reasoning_efforts` (unset: low, medium, high; [] = the
model does not reason), sent as `reasoning_effort` per request; nothing sent when nothing is asked and no
default is set; a 400 naming the field retried once without it and remembered per adapter.
"""

from __future__ import annotations

import asyncio
import json
import re
import stat
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.config import RemoteModelConfig
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))

from core import model_registry, remote_router  # noqa: E402
from inference.providers import (  # noqa: E402
    ClaudeCliProvider,
    OpenAICompatProvider,
    RemoteProviderError,
    native_effort,
)
from inference.providers.claude_cli import CLAUDE_EFFORT  # noqa: E402
from inference.providers.openai_compat import (  # noqa: E402
    DEFAULT_REASONING_EFFORTS,
    OPENAI_EFFORT,
)
from inference.providers.native_effort import (  # noqa: E402
    boss_default_effort,
    resolve_remote_effort,
)

BOSS_REFERENCE = (
    Path(__file__).resolve().parents[1] / "configs" / "boss" / "boss_reference.yaml"
)
_OK = json.dumps({"type": "result", "result": "ok", "usage": {}})


def _fake_claude(tmp_path: Path, payload: str = _OK) -> str:
    script = tmp_path / "fake_claude"
    script.write_text(
        "#!/bin/bash\n"
        'printf "%s\\n" "$@" > "$0.args"\n'
        'cat > "$0.stdin"\n'
        f"cat <<'EOF'\n{payload}\nEOF\n"
    )
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return str(script)


def _argv(bin_path: str) -> list[str]:
    """The fake CLI's argv, one argument per line (the empty --tools value included)."""
    return Path(bin_path + ".args").read_text().split("\n")[:-1]


def _sent_effort(bin_path: str):
    argv = _argv(bin_path)
    return argv[argv.index("--effort") + 1] if "--effort" in argv else None


@pytest.fixture(autouse=True)
def _fresh_warnings(monkeypatch):
    native_effort._legacy_warned.clear()
    warned: list[str] = []
    monkeypatch.setattr(
        native_effort.log, "warning", lambda msg, *a, **k: warned.append(msg % a)
    )
    return warned


@pytest.fixture
def boss_dir(tmp_path, monkeypatch):
    """configs/boss with a claude_cli base entry whose CLI is a fake."""
    configs = tmp_path / "configs"
    (configs / "boss").mkdir(parents=True)
    bin_path = _fake_claude(tmp_path)
    (configs / "boss" / "boss-x.yaml").write_text(
        f"provider: claude_cli\nmodel: claude-sonnet-5-5\nclaude_bin: {bin_path}\n"
    )
    monkeypatch.setattr(model_registry, "CONFIGS_DIR", configs)
    remote_router._adapters.clear()
    return SimpleNamespace(dir=configs / "boss", bin=bin_path)


def _entry(boss_dir, name: str, body: str) -> None:
    (boss_dir.dir / f"{name}.yaml").write_text(body)
    remote_router._adapters.clear()


# ── The mapping: Claude 5.5's levels on the line ─────────────────────────


@pytest.mark.parametrize(
    "effort,level,at",
    [
        (0, "low", 10),  # no off point through the CLI: 0 asks for Claude's least
        (10, "low", 10),
        (29, "low", 10),
        (30, "medium", 50),  # a tie between low and medium goes to the HIGHER
        (50, "medium", 50),
        (62, "medium", 50),
        (63, "high", 75),
        (75, "high", 75),
        (82, "high", 75),
        (83, "xhigh", 90),
        (90, "xhigh", 90),
        (94, "xhigh", 90),
        (95, "max", 100),  # a tie between xhigh and max goes to the HIGHER
        (100, "max", 100),
    ],
)
def test_claudes_levels_on_the_line(effort, level, at):
    served = ClaudeCliProvider("m").resolve_effort(effort)
    assert (served.line, served.at) == (level, at)
    assert served.think is True


def test_every_claude_point_thinks_and_the_five_cli_levels_are_covered():
    assert [(p.at, p.line) for p in CLAUDE_EFFORT.points] == [
        (10, "low"),
        (50, "medium"),
        (75, "high"),
        (90, "xhigh"),
        (100, "max"),
    ]
    assert all(p.think for p in CLAUDE_EFFORT.points), "the CLI cannot turn it off"
    assert CLAUDE_EFFORT.range is None


def test_nothing_requested_and_no_default_sends_nothing():
    """A boss's 'unset' is the vendor's default, not 0: locally unset means the
    cheapest point, which would move every unrouted boss call to low."""
    assert resolve_remote_effort(CLAUDE_EFFORT, None, default_effort=None) is None
    assert ClaudeCliProvider("m").resolve_effort(None) is None


def test_the_request_beats_the_entrys_default():
    p = ClaudeCliProvider("m", default_effort=50)
    assert p.resolve_effort(None).line == "medium"
    assert p.resolve_effort(100).line == "max"
    assert p.resolve_effort(0).line == "low", "0 is a request, not 'nothing'"


def test_the_active_local_config_never_leaks_onto_a_boss(monkeypatch):
    """The remote resolution passes its own config-like object: a resident model
    with thinking 'off' (or 'on') must not move a boss's level."""
    import formats.effort as fe

    monkeypatch.setattr(
        fe,
        "_active_model_cfg",
        lambda: SimpleNamespace(thinking="off", default_effort=0),
    )
    assert ClaudeCliProvider("m").resolve_effort(100).line == "max"
    assert ClaudeCliProvider("m").resolve_effort(None) is None


def test_the_one_resolver_does_the_work(monkeypatch):
    """No second resolver: the adapter hands the provider's points to
    formats.effort.resolve_effort."""
    seen = {}
    real = native_effort.resolve_effort

    def spy(schema, effort=None, *, model_cfg=None):
        seen["spec"] = schema.effort
        return real(schema, effort, model_cfg=model_cfg)

    monkeypatch.setattr(native_effort, "resolve_effort", spy)
    assert ClaudeCliProvider("m").resolve_effort(75).line == "high"
    assert seen["spec"] is CLAUDE_EFFORT


def test_a_junk_effort_raises():
    with pytest.raises(ValueError):
        ClaudeCliProvider("m").resolve_effort(101)
    with pytest.raises(ValueError):
        ClaudeCliProvider("m", default_effort=-1)


# ── The CLI command carries --effort per request ─────────────────────────


def test_the_cli_command_carries_the_requests_effort(tmp_path):
    bin_path = _fake_claude(tmp_path)
    p = ClaudeCliProvider("claude-sonnet-5-5", claude_bin=bin_path, timeout_s=10)

    r = asyncio.run(p.complete("hi", effort=100))
    assert _sent_effort(bin_path) == "max"
    assert (r.effort_point, r.native_effort) == (100, "max")

    r = asyncio.run(p.complete("hi", effort=10))
    assert _sent_effort(bin_path) == "low", "per request: the same adapter, a new level"
    assert r.effort_point == 10

    r = asyncio.run(p.complete("hi"))
    assert _sent_effort(bin_path) is None, "nothing requested, no default: no flag"
    assert (r.effort_point, r.native_effort) == (None, "")
    argv = _argv(bin_path)
    assert argv[argv.index("--model") + 1] == "claude-sonnet-5-5"
    assert argv[argv.index("--tools") + 1] == "", "tools stay out of view"


def test_the_entrys_default_effort_serves_a_request_that_sends_none(tmp_path):
    bin_path = _fake_claude(tmp_path)
    p = ClaudeCliProvider("m", claude_bin=bin_path, timeout_s=10, default_effort=50)
    asyncio.run(p.complete("hi"))
    assert _sent_effort(bin_path) == "medium"
    asyncio.run(p.complete("hi", effort=90))
    assert _sent_effort(bin_path) == "xhigh"


# ── Boss entries: default_effort, and the legacy string ──────────────────


def test_an_entry_takes_default_effort_end_to_end(boss_dir, _fresh_warnings):
    _entry(boss_dir, "boss-x-reader", "extends: boss-x\ndefault_effort: 50\n")
    cfg = model_registry.remote_config("boss-x-reader")
    assert cfg.default_effort == 50 and cfg.effort is None
    asyncio.run(remote_router.remote_completion("boss-x-reader", "hi"))
    assert _sent_effort(boss_dir.bin) == "medium"
    r = asyncio.run(remote_router.remote_completion("boss-x-reader", "hi", effort=95))
    assert _sent_effort(boss_dir.bin) == "max"
    assert r.effort_point == 100
    assert _fresh_warnings == []


def test_an_entry_with_no_effort_sends_none(boss_dir):
    """boss-opus / boss-sonnet / boss-haiku set nothing: an unrouted call keeps
    the CLI's own default, as before."""
    asyncio.run(remote_router.remote_completion("boss-x", "hi"))
    assert _sent_effort(boss_dir.bin) is None
    asyncio.run(remote_router.remote_completion("boss-x", "hi", effort=100))
    assert _sent_effort(boss_dir.bin) == "max"


@pytest.mark.parametrize(
    "legacy,level",
    [("medium", "medium"), ("low", "low"), ("high", "high"), ("max", "max")],
)
def test_the_legacy_effort_string_is_still_accepted(
    boss_dir, _fresh_warnings, legacy, level
):
    """`effort: <name>` (boss-sonnet-reader's form until 2026-12-04) reads through
    the legacy table for one transition, with a deprecation warning."""
    _entry(boss_dir, "boss-x-old", f"extends: boss-x\neffort: {legacy}\n")
    asyncio.run(remote_router.remote_completion("boss-x-old", "hi"))
    assert _sent_effort(boss_dir.bin) == level
    assert len(_fresh_warnings) == 1 and "DEPRECATED" in _fresh_warnings[0]
    # the request still beats it
    asyncio.run(remote_router.remote_completion("boss-x-old", "hi", effort=0))
    assert _sent_effort(boss_dir.bin) == "low"
    assert len(_fresh_warnings) == 1, "warned once per entry and value"


def test_the_legacy_xhigh_goes_through_the_one_table_to_max():
    """The legacy table puts xhigh at 100, so a legacy `effort: xhigh` now serves
    Claude's max (the old field sent xhigh as-is). boss_reference.yaml says to
    write default_effort 90 for xhigh. No entry in the repo sets it."""
    cfg = SimpleNamespace(default_effort=None, effort="xhigh")
    assert boss_default_effort(cfg, "e") == 100
    assert ClaudeCliProvider("m", default_effort=100).resolve_effort(None).line == "max"


def test_default_effort_beats_the_legacy_string_loudly(_fresh_warnings):
    cfg = SimpleNamespace(default_effort=90, effort="low")
    assert boss_default_effort(cfg, "e") == 90
    assert "ignored" in _fresh_warnings[0]


def test_an_unknown_legacy_name_fails_the_entry(boss_dir):
    _entry(boss_dir, "boss-x-bad", "extends: boss-x\neffort: ultra\n")
    with pytest.raises(ValueError):
        remote_router.get_adapter("boss-x-bad")


@pytest.mark.parametrize("bad", ["50", "medium", True, 101, -1, 7.5])
def test_default_effort_is_a_strict_int(boss_dir, bad):
    # repr() writes YAML of the same type: '50' a string, True a bool, 7.5 a float
    _entry(boss_dir, "boss-x-junk", f"extends: boss-x\ndefault_effort: {bad!r}\n")
    with pytest.raises(ValueError):
        model_registry.remote_config("boss-x-junk")


def test_an_entry_with_default_effort_lists_without_error(boss_dir):
    _entry(boss_dir, "boss-x-reader", "extends: boss-x\ndefault_effort: 50\n")
    entries = {e.name: e for e in model_registry.list_models()}
    assert entries["boss-x-reader"].error is None
    assert entries["boss-x-reader"].provider == "claude_cli"


# ── openai_compat: OpenAI's reasoning levels on the line ─────────────────

_ALL_LEVELS = ["none", "minimal", "low", "medium", "high", "xhigh"]
_OPENAI_OK = {"choices": [{"message": {"content": "ok"}}], "usage": {}}
# OpenAI's own shape for a model that takes no reasoning_effort
_REFUSED = {
    "error": {
        "message": "Unsupported parameter: 'reasoning_effort' is not supported "
        "with this model.",
        "type": "invalid_request_error",
        "param": "reasoning_effort",
        "code": "unsupported_parameter",
    }
}


def _openai(**kw) -> OpenAICompatProvider:
    return OpenAICompatProvider("m", base_url="http://localhost:9/v1", **kw)


@pytest.fixture
def openai_server(monkeypatch):
    """A mocked /chat/completions: records each request body; answers from
    ``replies`` (status, json) in order, then 200 "ok"."""
    import httpx

    server = SimpleNamespace(bodies=[], replies=[])

    def handler(request: httpx.Request) -> httpx.Response:
        server.bodies.append(json.loads(request.content))
        status, body = server.replies.pop(0) if server.replies else (200, _OPENAI_OK)
        return httpx.Response(status, json=body)

    orig_client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kw: orig_client(transport=httpx.MockTransport(handler), **kw),
    )
    return server


def _sent_level(server):
    return server.bodies[-1].get("reasoning_effort")


def test_openais_levels_and_the_default_list():
    assert [(p.at, p.line, p.think) for p in OPENAI_EFFORT.points] == [
        (0, "none", False),
        (5, "minimal", True),
        (10, "low", True),
        (50, "medium", True),
        (75, "high", True),
        (100, "xhigh", True),  # OpenAI's top level (Claude's xhigh is 90, under max)
    ]
    assert OPENAI_EFFORT.range is None
    assert DEFAULT_REASONING_EFFORTS == ("low", "medium", "high")


@pytest.mark.parametrize(
    "effort,level,at",
    [
        (0, "none", 0),
        (2, "none", 0),
        (3, "minimal", 5),
        (7, "minimal", 5),
        (8, "low", 10),
        (29, "low", 10),
        (30, "medium", 50),  # a tie between low and medium goes to the HIGHER
        (62, "medium", 50),
        (63, "high", 75),
        (87, "high", 75),
        (88, "xhigh", 100),
        (100, "xhigh", 100),
    ],
)
def test_every_openai_level_accepted(effort, level, at):
    served = _openai(reasoning_efforts=_ALL_LEVELS).resolve_effort(effort)
    assert (served.line, served.at) == (level, at)
    assert served.think is (level != "none")


@pytest.mark.parametrize(
    "effort,level,at",
    [
        (0, "low", 10),  # no "none" in the list: 0 serves the lowest level
        (29, "low", 10),
        (30, "medium", 50),  # tie -> the higher
        (62, "medium", 50),
        (63, "high", 75),
        (100, "high", 75),  # no xhigh in the list
    ],
)
def test_the_default_list_is_low_medium_high(effort, level, at):
    served = _openai().resolve_effort(effort)
    assert (served.line, served.at) == (level, at)


@pytest.mark.parametrize(
    "levels,effort,level",
    [
        (["minimal", "low", "medium", "high"], 0, "minimal"),  # GPT-5: no none
        (["minimal", "low", "medium", "high"], 100, "high"),
        (["none", "low", "medium", "high", "xhigh"], 0, "none"),
        (["none", "low", "medium", "high", "xhigh"], 4, "none"),
        (["none", "low", "medium", "high", "xhigh"], 5, "low"),  # tie none/low
        (["none", "low", "high"], 42, "low"),
        (["none", "low", "high"], 43, "high"),
        (["none", "medium"], 25, "medium"),  # tie none/medium -> the higher
        (["xhigh", "low"], 54, "low"),  # the list's order does not matter
        (["xhigh", "low"], 55, "xhigh"),  # tie low/xhigh -> the higher
    ],
)
def test_a_custom_list_restricts_resolution(levels, effort, level):
    assert _openai(reasoning_efforts=levels).resolve_effort(effort).line == level


def test_openai_compat_uses_the_one_resolver(monkeypatch):
    seen = {}
    real = native_effort.resolve_effort

    def spy(schema, effort=None, *, model_cfg=None):
        seen["ats"] = [p.at for p in schema.effort.points]
        return real(schema, effort, model_cfg=model_cfg)

    monkeypatch.setattr(native_effort, "resolve_effort", spy)
    assert _openai(reasoning_efforts=["none", "high"]).resolve_effort(40).line == "high"
    assert seen["ats"] == [0, 75], "the entry's levels only"


def test_openai_compat_sends_the_requests_level(openai_server):
    p = _openai()
    r = asyncio.run(p.complete("hi", effort=100))
    assert _sent_level(openai_server) == "high"
    assert (r.effort_point, r.native_effort) == (75, "high")
    r = asyncio.run(p.complete("hi", effort=0))
    assert _sent_level(openai_server) == "low", "per request: the same adapter"
    assert r.effort_point == 10

    p = _openai(reasoning_efforts=_ALL_LEVELS)
    r = asyncio.run(p.complete("hi", effort=0))
    assert _sent_level(openai_server) == "none"
    assert (r.effort_point, r.native_effort) == (0, "none")
    body = openai_server.bodies[-1]
    assert isinstance(body["reasoning_effort"], str), "a top-level string field"


def test_openai_compat_no_effort_and_no_default_sends_nothing(openai_server):
    """As for claude_cli: unset means the server's default, not 0."""
    p = _openai(reasoning_efforts=_ALL_LEVELS)
    assert p.resolve_effort(None) is None
    r = asyncio.run(p.complete("hi"))
    assert "reasoning_effort" not in openai_server.bodies[-1]
    assert (r.effort_point, r.native_effort) == (None, "")


def test_openai_compat_default_effort_serves_a_request_that_sends_none(openai_server):
    p = _openai(default_effort=50)
    r = asyncio.run(p.complete("hi"))
    assert _sent_level(openai_server) == "medium" and r.effort_point == 50
    asyncio.run(p.complete("hi", effort=100))
    assert _sent_level(openai_server) == "high", "the request beats the default"
    asyncio.run(p.complete("hi", effort=0))
    assert _sent_level(openai_server) == "low", "0 is a request, not 'nothing'"


def test_an_empty_list_sends_nothing(openai_server):
    """reasoning_efforts: [] = the model does not reason (the opt-out)."""
    p = _openai(reasoning_efforts=[])
    assert p.resolve_effort(100) is None
    r = asyncio.run(p.complete("hi", effort=100))
    assert not any("effort" in k for k in openai_server.bodies[-1])
    assert (r.effort_point, r.native_effort) == (None, "")
    with pytest.raises(ValueError):
        p.resolve_effort(101)  # a junk effort still fails at the boundary


@pytest.mark.parametrize("status", [400, 422])
def test_a_refusal_naming_reasoning_effort_retries_without_it_and_remembers(
    openai_server, _fresh_warnings, status
):
    openai_server.replies = [(status, _REFUSED)]
    p = _openai()
    r = asyncio.run(p.complete("hi", effort=50))
    assert r.text == "ok"
    assert [b.get("reasoning_effort") for b in openai_server.bodies] == ["medium", None]
    assert "reasoning_effort" not in openai_server.bodies[1], "retried WITHOUT it"
    assert (r.effort_point, r.native_effort) == (None, ""), "nothing was served"
    assert (
        len(_fresh_warnings) == 1 and "refused reasoning_effort" in _fresh_warnings[0]
    )

    # remembered: the next call does not send it, and does not warn again
    r = asyncio.run(p.complete("hi", effort=100))
    assert len(openai_server.bodies) == 3
    assert "reasoning_effort" not in openai_server.bodies[2]
    assert r.effort_point is None
    assert len(_fresh_warnings) == 1

    # per ADAPTER: a fresh adapter (the entry edited) sends it again
    asyncio.run(_openai().complete("hi", effort=100))
    assert _sent_level(openai_server) == "high"


@pytest.mark.parametrize(
    "status,body,effort",
    [
        (400, {"error": {"message": "max_tokens is too large"}}, 50),
        (500, _REFUSED, 50),  # names the field, but not a refusal of it
        (400, _REFUSED, None),  # the field was not sent: nothing to drop
    ],
)
def test_other_errors_pass_through_unchanged(
    openai_server, _fresh_warnings, status, body, effort
):
    openai_server.replies = [(status, body)]
    p = _openai()
    with pytest.raises(RemoteProviderError, match=f"HTTP {status}"):
        asyncio.run(p.complete("hi", effort=effort))
    assert len(openai_server.bodies) == 1, "no retry"
    assert _fresh_warnings == []
    asyncio.run(p.complete("hi", effort=75))
    assert _sent_level(openai_server) == "high", "nothing remembered"


def test_a_failed_retry_raises_the_retrys_error(openai_server):
    openai_server.replies = [(400, _REFUSED), (503, {"error": "overloaded"})]
    with pytest.raises(RemoteProviderError, match="HTTP 503"):
        asyncio.run(_openai().complete("hi", effort=50))
    assert len(openai_server.bodies) == 2


def test_an_openai_compat_entry_takes_default_effort_and_its_levels(
    boss_dir, openai_server
):
    """End to end: the registry validates the entry, the router builds the
    adapter with the entry's levels and default."""
    _entry(
        boss_dir,
        "boss-lm",
        "provider: openai_compat\nmodel: gpt-x\nbase_url: http://h/v1\n"
        "reasoning_efforts: [none, low, medium, high, xhigh]\ndefault_effort: 90\n",
    )
    r = asyncio.run(remote_router.remote_completion("boss-lm", "hi"))
    assert _sent_level(openai_server) == "xhigh" and r.effort_point == 100
    r = asyncio.run(remote_router.remote_completion("boss-lm", "hi", effort=0))
    assert _sent_level(openai_server) == "none" and r.effort_point == 0
    assert openai_server.bodies[-1]["model"] == "gpt-x"


def test_an_openai_compat_entry_without_effort_fields_sends_nothing_unasked(
    boss_dir, openai_server
):
    _entry(
        boss_dir,
        "boss-lm",
        "provider: openai_compat\nmodel: x\nbase_url: http://h/v1\n",
    )
    asyncio.run(remote_router.remote_completion("boss-lm", "hi"))
    assert "reasoning_effort" not in openai_server.bodies[-1]
    asyncio.run(remote_router.remote_completion("boss-lm", "hi", effort=100))
    assert _sent_level(openai_server) == "high", "the default list: low, medium, high"


# ── openai_compat entries: the config's rules ────────────────────────────

_LM = "provider: openai_compat\nmodel: x\nbase_url: http://h/v1\n"


@pytest.mark.parametrize(
    "extra,levels",
    [
        ("", None),
        ("reasoning_efforts: []\n", []),
        ("reasoning_efforts: [high, low]\n", ["high", "low"]),
        (f"reasoning_efforts: [{', '.join(_ALL_LEVELS)}]\n", _ALL_LEVELS),
    ],
)
def test_reasoning_efforts_loads(boss_dir, extra, levels):
    _entry(boss_dir, "boss-lm", _LM + extra)
    assert model_registry.remote_config("boss-lm").reasoning_efforts == levels


@pytest.mark.parametrize(
    "extra,match",
    [
        ("reasoning_efforts: [ultra]\n", "unknown level"),
        ("reasoning_efforts: [High]\n", "unknown level"),  # exact names only
        ("reasoning_efforts: [max]\n", "unknown level"),  # Claude's, not OpenAI's
        ("reasoning_efforts: [off]\n", "unknown level"),  # YAML reads off as false
        ("reasoning_efforts: [10]\n", "unknown level"),
        ("reasoning_efforts: low\n", "must be a list"),
        ("reasoning_efforts: [low, low]\n", "listed twice"),
        ("reasoning_efforts: []\ndefault_effort: 50\n", "does not reason"),
        ("effort: high\n", "DEPRECATED"),  # the old CLI level was never read here
    ],
)
def test_bad_openai_compat_effort_fields_fail_the_entry(boss_dir, extra, match):
    _entry(boss_dir, "boss-lm", _LM + extra)
    with pytest.raises(ValueError, match=match):
        model_registry.remote_config("boss-lm")


def test_openai_compat_takes_default_effort(boss_dir):
    _entry(boss_dir, "boss-lm", _LM + "default_effort: 50\n")
    assert model_registry.remote_config("boss-lm").default_effort == 50
    _entry(boss_dir, "boss-lm", _LM + "default_effort: '50'\n")
    with pytest.raises(ValueError, match="default_effort"):
        model_registry.remote_config("boss-lm")  # the same strict int


def test_reasoning_efforts_is_refused_on_claude_cli(boss_dir):
    _entry(boss_dir, "boss-x-lv", "extends: boss-x\nreasoning_efforts: [low]\n")
    with pytest.raises(ValueError, match="openai_compat field"):
        model_registry.remote_config("boss-x-lv")


# ── The GraphQL remote route threads the effort and reports the point ────


def test_the_remote_route_threads_the_effort_and_reports_the_point(monkeypatch):
    from api import graphql_api as gql

    seen = {}

    async def fake_remote(name, prompt, **kw):
        seen.update(kw)
        return SimpleNamespace(
            text="ok", input_tokens=1, output_tokens=1, effort_point=100
        )

    monkeypatch.setattr(remote_router, "resolve_route", lambda name: object())
    monkeypatch.setattr(remote_router, "remote_completion", fake_remote)
    req = SimpleNamespace(model="boss-sonnet", prompt="P", static_prefix=None,
                          max_tokens=8, temperature=0.4, effort=100)  # fmt: skip
    resp = asyncio.run(gql._serve_remote_if_routed(req))
    assert seen["effort"] == 100
    assert (resp.requested_effort, resp.effort_point) == (100, 100)

    # the DEPRECATED `reasoning` alias reaches it through the same validation
    req.effort, req.reasoning = None, "medium"
    asyncio.run(gql._serve_remote_if_routed(req))
    assert seen["effort"] == 50

    req.reasoning = None
    resp = asyncio.run(gql._serve_remote_if_routed(req))
    assert seen["effort"] is None and resp.requested_effort is None


def test_the_completion_query_hands_the_effort_to_a_boss(monkeypatch):
    """Through the real `completion` resolver: a request naming a boss entry
    carries its effort to the provider."""
    from api import graphql_api as gql

    seen = {}

    async def fake_remote(name, prompt, **kw):
        seen.update(kw)
        return SimpleNamespace(
            text="ok", input_tokens=1, output_tokens=1, effort_point=90
        )

    monkeypatch.setattr(remote_router, "resolve_route", lambda name: object())
    monkeypatch.setattr(remote_router, "remote_completion", fake_remote)
    req = gql.CompletionRequest(prompt="P", model="boss-sonnet", effort=90)
    resp = asyncio.run(gql.Query().completion(req))
    assert seen["effort"] == 90
    assert (resp.requested_effort, resp.effort_point) == (90, 90)


# ── The repository's entries and boss_reference.yaml ─────────────────────


def test_the_repository_reader_rests_at_claudes_medium(monkeypatch):
    monkeypatch.setattr(
        model_registry,
        "CONFIGS_DIR",
        Path(__file__).resolve().parents[1] / "configs",
    )
    cfg = model_registry.remote_config("boss-sonnet-reader")
    assert cfg.default_effort == 50 and cfg.effort is None
    p = ClaudeCliProvider(cfg.model, default_effort=boss_default_effort(cfg))
    assert p.resolve_effort(None).line == "medium"


def test_boss_reference_parses_and_never_routes(monkeypatch):
    configs = Path(__file__).resolve().parents[1] / "configs"
    monkeypatch.setattr(model_registry, "CONFIGS_DIR", configs)
    assert isinstance(yaml.safe_load(BOSS_REFERENCE.read_text()), dict)
    assert model_registry.remote_config("boss_reference") is None
    assert "boss_reference" not in {e.name for e in model_registry.list_models()}
    with pytest.raises(KeyError):
        model_registry.resolve("boss_reference")


@pytest.mark.parametrize(
    "field",
    sorted(set(RemoteModelConfig.model_fields) | {"extends"}),
)
def test_boss_reference_documents_every_field(field):
    text = BOSS_REFERENCE.read_text()
    assert re.search(
        rf"(^|[\s#]){re.escape(field)}\s*:", text, re.M
    ), f"RemoteModelConfig.{field} is missing from configs/boss/boss_reference.yaml"


def test_boss_reference_documents_each_providers_effort():
    text = BOSS_REFERENCE.read_text()
    for level, at in (("low", 10), ("medium", 50), ("high", 75), ("xhigh", 90),
                      ("max", 100)):  # fmt: skip
        assert re.search(rf"^#\s+{at}\s+{level}\b", text, re.M), (level, at)
    # OpenAI's table: at, level, think, one row per point of OPENAI_EFFORT
    for p in OPENAI_EFFORT.points:
        think = "on" if p.think else "off"
        assert re.search(rf"^#\s+{p.at}\s+{p.line}\s+{think}\b", text, re.M), p
    assert "openai_compat: OpenAI's reasoning levels" in text
    assert "reasoning_efforts" in text
