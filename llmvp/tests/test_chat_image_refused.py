"""/v1/chat/completions refuses image requests with a 400 that names GraphQL.

WHY IT MATTERS. Vision is served through the GraphQL ``visionCompletion``
mutation only; the REST vision routes (``/v1/vision`` and the image path of
``/v1/chat/completions``) were removed on 2026-12-04 (operator: "basically
depreciated in favor of vision behind graphql"). An OpenAI client may still
post an image to /v1/chat/completions. Without the refusal that request would
reach run_chat_completion, whose prompt builder flattens content to ``str``:
the image is DROPPED and the model answers the text alone, fluently and
wrongly, with no error. Shape-based detection is the guard, and the 400 tells
the caller where vision lives.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from api.rest_api import _has_image_part  # noqa: E402

TEXT_ONLY = [{"role": "user", "content": "hello"}]
PARTS_TEXT_ONLY = [
    {"role": "user", "content": [{"type": "text", "text": "hello"}]},
]
WITH_URL = [
    {
        "role": "user",
        "content": [
            {"type": "text", "text": "what is this"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
        ],
    }
]
WITH_PATH = [
    {"role": "user", "content": [{"type": "image_path", "path": "/x/y.png"}]},
]


# ── detection ─────────────────────────────────────────────────────────


def test_plain_string_content_is_not_an_image():
    assert _has_image_part(TEXT_ONLY) is False


def test_text_parts_are_not_an_image():
    assert _has_image_part(PARTS_TEXT_ONLY) is False


def test_image_url_part_detected():
    assert _has_image_part(WITH_URL) is True


def test_image_path_part_detected():
    assert _has_image_part(WITH_PATH) is True


def test_image_in_a_later_message_detected():
    """A multi-turn conversation may carry the image anywhere."""
    assert _has_image_part(PARTS_TEXT_ONLY + WITH_URL) is True


def test_empty_and_malformed_do_not_crash():
    """Detection runs before validation, so it must tolerate junk rather than
    500 on it."""
    assert _has_image_part([]) is False
    assert _has_image_part([{}]) is False
    assert _has_image_part([{"role": "user"}]) is False
    assert _has_image_part([{"role": "user", "content": [None]}]) is False
    assert _has_image_part([{"role": "user", "content": [{}]}]) is False
    assert _has_image_part([None]) is False


# ── the endpoint ──────────────────────────────────────────────────────


def _client(monkeypatch, calls: list):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    import api.rest_api as rest

    async def fake_chat(**kwargs):
        calls.append(kwargs)
        return "a text answer", 3

    monkeypatch.setattr(rest, "run_chat_completion", fake_chat)
    app = FastAPI()
    app.include_router(rest.router)
    return TestClient(app, raise_server_exceptions=False)


def test_an_image_request_is_refused_with_400_naming_graphql(
    installed_config, monkeypatch
):
    """The refusal is a 400, it names the GraphQL route, and the text path is
    never reached (so the image cannot be silently dropped)."""
    calls: list = []
    client = _client(monkeypatch, calls)
    for messages in (WITH_URL, WITH_PATH, PARTS_TEXT_ONLY + WITH_URL):
        r = client.post("/chat/completions", json={"messages": messages})
        assert r.status_code == 400, r.text
        detail = r.json()["detail"]
        assert "visionCompletion" in detail
        assert "GraphQL" in detail
    assert calls == []


def test_an_image_request_naming_a_model_is_still_refused(
    installed_config, monkeypatch
):
    calls: list = []
    client = _client(monkeypatch, calls)
    r = client.post(
        "/chat/completions", json={"messages": WITH_URL, "model": "paddle-ocr-vl"}
    )
    assert r.status_code == 400
    assert calls == []


def test_a_text_request_still_takes_the_text_path(installed_config, monkeypatch):
    """Routing is decided by content shape, not by who is being addressed: a
    text request naming a vision model must still be answered as text."""
    calls: list = []
    client = _client(monkeypatch, calls)
    for messages in (TEXT_ONLY, PARTS_TEXT_ONLY):
        r = client.post(
            "/chat/completions", json={"messages": messages, "model": "paddle-ocr-vl"}
        )
        assert r.status_code == 200, r.text
        assert r.json()["choices"][0]["message"]["content"] == "a text answer"
    assert len(calls) == 2


def test_the_rest_vision_route_is_gone(installed_config, monkeypatch):
    """/v1/vision was removed, not stubbed: no route answers there."""
    client = _client(monkeypatch, [])
    r = client.post("/vision", json={"messages": WITH_URL})
    assert r.status_code == 404
