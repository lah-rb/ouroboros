"""The vision callers DECLARE their effort (D1, operator 2026-12-04), and send no reply limit (2026-12-21).

"Ideally we have the callers set the effort they expect and leave
default_effort the global default." LLMVP now resolves an absent vision effort
at the serving config's default_effort (muse rests at 10, which thinks), so
every figure and OCR reader that relied on absence for its no-thinking shape
sends effort 0. Table triage keeps its 50 (a judge).
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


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


def _server(monkeypatch, module, text="read ok"):
    """Patch ``module``'s urlopen with an LLMVP that answers every vision read;
    returns the list of request values it was sent."""
    sent: list[dict] = []

    def fake_urlopen(req, timeout=0):
        body = json.loads(req.data.decode())
        request = (body.get("variables") or {}).get("request") or (
            body.get("variables") or {}
        ).get("r")
        sent.append(dict(request))
        return _Resp({"data": {"visionCompletion": {"text": text, "visionModel": "m"}}})

    monkeypatch.setattr(module.urllib.request, "urlopen", fake_urlopen)
    return sent


# ── the raw GraphQL readers (their own venvs: no agent imports) ────────


def test_figtext_sends_effort_zero(monkeypatch):
    fr = _load_tool("_fig_review_effort_test", "tools", "fig_review", "fig_review.py")
    sent = _server(monkeypatch, fr)
    for _ in range(2):
        text, served = fr._graphql_vision(
            "http://mac:8008", "describe", "data:image/png;base64,AA", 0.2
        )
        assert (text, served) == ("read ok", "m")
    assert [r.get("effort") for r in sent] == [0, 0]
    assert all("reasoning" not in r for r in sent)
    assert all("maxTokens" not in r for r in sent), "the window, not a cap (2026-12-21)"


def test_the_ovis_reread_sends_effort_zero(monkeypatch):
    from agent.actions import ocr_loop_actions as M

    sent: list[dict] = []

    def fake_graphql_sync(endpoint, query, variables=None, timeout=None):
        sent.append(dict(variables["request"]))
        return {"data": {"visionCompletion": {"text": "page text", "visionModel": "m"}}}

    monkeypatch.setattr(M, "graphql_sync", fake_graphql_sync)
    for _ in range(2):
        assert M.read_page("http://box:8008/graphql", b"png", "m") == "page text"
    assert [r.get("effort") for r in sent] == [0, 0]
    assert all("reasoning" not in r for r in sent)


def test_the_caption_pass_sends_effort_zero(monkeypatch, tmp_path):
    cv = _load_tool(
        "_figtext_caption_effort_test", "tools", "figtext_caption_vision.py"
    )
    sent = _server(monkeypatch, cv.llmvp_wire, text="Figure 2. Raman spectra.")
    for _ in range(2):
        assert cv.ask(str(tmp_path / "crop.png")) == "Figure 2. Raman spectra."
    assert [r.get("effort") for r in sent] == [0, 0]
    assert all("reasoning" not in r for r in sent)
    assert all("maxTokens" not in r for r in sent), "the window, not a cap (2026-12-21)"


def test_the_axis_read_sends_effort_zero(monkeypatch, tmp_path):
    from tools.figure_digitizer import graphmeta as G

    sent = _server(monkeypatch, G.llmvp_wire, text='{"is_plot": true}')
    img = tmp_path / "plot.png"
    img.write_bytes(b"png")
    for _ in range(2):
        out = G.ask_structured(str(img), url="http://box:8008/graphql")
        assert out is not None and out["is_plot"] is True
    assert [r.get("effort") for r in sent] == [0, 0]
    assert all("reasoning" not in r for r in sent)
    assert all("maxTokens" not in r for r in sent), "the window, not a cap (2026-12-21)"


def test_the_ovis_reread_cuts_the_echoed_page_from_an_error(monkeypatch):
    """graphql-core echoes the whole request value (the page's base64) in a
    refusal; the reader's error keeps only its head."""
    from agent.actions import ocr_loop_actions as M

    echo = "Variable '$r' got invalid value " + "A" * 50_000

    def fake_graphql_sync(endpoint, query, variables=None, timeout=None):
        return {"errors": [{"message": echo}]}

    monkeypatch.setattr(M, "graphql_sync", fake_graphql_sync)
    with pytest.raises(RuntimeError) as err:
        M.read_page("http://box:8008/graphql", b"png", "m")
    assert len(str(err.value)) <= 300 and "invalid value" in str(err.value)
