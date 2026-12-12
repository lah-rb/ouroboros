"""The vision callers DECLARE their effort (D1, operator 2026-12-04).

"Ideally we have the callers set the effort they expect and leave
default_effort the global default." LLMVP now resolves an absent vision effort
at the serving config's default_effort (muse rests at 10, which thinks), so
every figure and OCR reader that relied on absence for its no-thinking shape
sends effort 0. Table triage keeps its 50 (a judge).

THE OLD-SERVER TRAP. The Mac's LLMVP, the 3060 box and a fleet checkout run
code from before the effort line until a weekend sync. They refuse `effort`;
the agent falls back to legacy names, and 0 is "none" -- but on an OLD vision
path any `reasoning` name, "none" included, counts as "an effort was asked
for" and removes the forced content channel. That server's ABSENT effort is
the no-thinking shape, so on vision 0 goes out as no field at all.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import os
import sys

import pytest

from agent.effects.inference import InferenceEffect, InferenceResult
from agent.effort import legacy_reasoning_name, legacy_vision_reasoning_name

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SECRET = "SECRET-PROMPT-TEXT"


def _refusal(type_name: str = "VisionCompletionRequest") -> str:
    """graphql-core's message for an unknown request field: it echoes the
    WHOLE request value, prompt included, ahead of the clause."""
    return (
        f"Variable '$request' got invalid value {{'prompt': '{_SECRET}', "
        f"'effort': 0}}; Field 'effort' is not defined by type '{type_name}'."
    )


def _load_tool(name: str, *parts: str):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_ROOT, *parts))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class _Resp:
    def __init__(self, body: dict):
        self._body = json.dumps(body).encode()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self):
        return self._body


def _old_server(monkeypatch, module, text="read ok"):
    """Patch ``module``'s urlopen with an LLMVP that predates `effort`; returns
    the list of request values it was sent."""
    sent: list[dict] = []

    def fake_urlopen(req, timeout=0):
        body = json.loads(req.data.decode())
        request = (body.get("variables") or {}).get("request") or (
            body.get("variables") or {}
        ).get("r")
        sent.append(dict(request))
        if "effort" in request:
            return _Resp({"errors": [{"message": _refusal()}]})
        return _Resp({"data": {"visionCompletion": {"text": text, "visionModel": "m"}}})

    monkeypatch.setattr(module.urllib.request, "urlopen", fake_urlopen)
    return sent


# ── the table ─────────────────────────────────────────────────────────


def test_vision_never_sends_none_to_an_old_server():
    for effort in range(0, 5):
        assert legacy_reasoning_name(effort) == "none"
        assert legacy_vision_reasoning_name(effort) is None
    for effort in (5, 10, 50, 75, 100):
        assert legacy_vision_reasoning_name(effort) == legacy_reasoning_name(effort)


# ── the effect: the old-server fallback on the vision path ────────────


def _capture(eff: InferenceEffect) -> list[dict]:
    sent: list[dict] = []

    async def fake(client, body, **kw):
        req = dict(body["variables"]["request"])
        sent.append(req)
        if "effort" in req:
            return InferenceResult(text="", tokens_generated=0, error=_refusal())
        return InferenceResult(text="ok", tokens_generated=1, finished=True)

    async def _no_client():
        return object()

    eff._request_with_health_watchdog = fake  # type: ignore[method-assign]
    eff._get_client = _no_client  # type: ignore[method-assign]
    return sent


@pytest.mark.asyncio
async def test_an_old_vision_server_gets_no_reasoning_field_for_effort_zero(tmp_path):
    img = tmp_path / "p.png"
    img.write_bytes(b"png")
    eff = InferenceEffect(endpoint="http://192.168.1.209:8008/graphql")
    sent = _capture(eff)
    # learns the route's age on the first refusal, re-sends with NO field
    assert (await eff.run_vision("read", str(img), effort=0)).text == "ok"
    # known old: no field at once, for 0 and for anything that maps to "none"
    assert (await eff.run_vision("read", str(img), effort=0)).text == "ok"
    assert (await eff.run_vision("read", str(img), effort=3)).text == "ok"
    # a thinking effort still maps by the table (table triage's 50)
    assert (await eff.run_vision("judge", str(img), effort=50)).text == "ok"
    assert [(r.get("effort"), r.get("reasoning")) for r in sent] == [
        (0, None),
        (None, None),
        (None, None),
        (None, None),
        (None, "medium"),
    ]
    assert all("reasoning" not in r for r in sent[:4])
    # the TEXT path on the same route still says "none": only vision's
    # absent is the no-thinking shape
    await eff.run_inference("t", {"effort": 0})
    assert sent[-1].get("reasoning") == "none"


@pytest.mark.asyncio
async def test_the_refusal_logs_the_route_and_the_error_never_the_prompt(caplog):
    """#34 (accepted 2026-12-04): graphql-core echoes the whole request value
    in the refusal; logging it put every prompt (and, on vision, the base64
    image) in the log at ERROR."""
    eff = InferenceEffect(endpoint="http://192.168.1.209:8008/graphql")
    eff._watchdog_grace_s = 10

    class _Response:
        def raise_for_status(self):
            return None

        def json(self):
            return {"errors": [{"message": _refusal("CompletionRequest")}]}

    class _Client:
        async def post(self, *a, **kw):
            return _Response()

    async def _no_poll(query):
        return {}

    eff._poll_health = _no_poll  # type: ignore[method-assign]
    with caplog.at_level(logging.DEBUG, logger="agent.effects.inference"):
        result = await eff._request_once_with_watchdog(
            _Client(),
            {"query": "q", "variables": {"request": {"prompt": _SECRET}}},
        )
    assert result.error  # the caller still sees it, and re-sends
    logged = [r.getMessage() for r in caplog.records]
    assert not any(_SECRET in m for m in logged), logged
    assert not any(r.levelno >= logging.ERROR for r in caplog.records)
    assert any(
        "192.168.1.209" in m
        and "Field 'effort' is not defined by type 'CompletionRequest'" in m
        for m in logged
    ), logged


# ── the raw GraphQL readers (their own venvs: no agent imports) ────────


def test_figtext_sends_effort_zero_and_drops_it_for_an_old_server(monkeypatch):
    fr = _load_tool("_fig_review_effort_test", "tools", "fig_review", "fig_review.py")
    monkeypatch.setattr(fr, "_NO_EFFORT_URLS", set())
    sent = _old_server(monkeypatch, fr)
    for _ in range(2):
        text, served = fr._graphql_vision(
            "http://mac:8008", "describe", "data:image/png;base64,AA", 800, 0.2
        )
        assert (text, served) == ("read ok", "m")
    assert [r.get("effort") for r in sent] == [0, None, None]
    assert all("reasoning" not in r for r in sent)


def test_the_ovis_reread_sends_effort_zero(monkeypatch):
    from agent.actions import ocr_loop_actions as M

    sent: list[dict] = []

    def fake_urlopen(req, timeout=0):
        sent.append(dict(json.loads(req.data.decode())["variables"]["r"]))
        return _Resp(
            {"data": {"visionCompletion": {"text": "page text", "visionModel": "m"}}}
        )

    monkeypatch.setattr(M.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(M, "MODEL", "m")
    for _ in range(2):
        assert M.read_page("http://box:8008/graphql", b"png") == "page text"
    assert [r.get("effort") for r in sent] == [0, 0]
    assert all("reasoning" not in r for r in sent)


def test_the_caption_pass_sends_effort_zero_and_drops_it_for_an_old_server(
    monkeypatch, tmp_path
):
    cv = _load_tool(
        "_figtext_caption_effort_test", "tools", "figtext_caption_vision.py"
    )
    monkeypatch.setattr(cv, "_effort_unsupported", False)
    sent = _old_server(monkeypatch, cv, text="Figure 2. Raman spectra.")
    for _ in range(2):
        assert cv.ask(str(tmp_path / "crop.png")) == "Figure 2. Raman spectra."
    assert [r.get("effort") for r in sent] == [0, None, None]
    assert all("reasoning" not in r for r in sent)


def test_the_axis_read_sends_effort_zero_and_drops_it_for_an_old_server(
    monkeypatch, tmp_path
):
    from tools.figure_digitizer import graphmeta as G

    monkeypatch.setattr(G, "_NO_EFFORT_URLS", set())
    sent = _old_server(monkeypatch, G, text='{"is_plot": true}')
    img = tmp_path / "plot.png"
    img.write_bytes(b"png")
    for _ in range(2):
        out = G.ask_structured(str(img), url="http://old:8008/graphql")
        assert out is not None and out["is_plot"] is True
    assert [r.get("effort") for r in sent] == [0, None, None]
    assert all("reasoning" not in r for r in sent)


def test_table_triage_keeps_its_judging_effort():
    from agent.table_triage import TRIAGE_EFFORT

    assert TRIAGE_EFFORT == 50
