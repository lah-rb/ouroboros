"""probe_xml7.Server.one retries a failed request and, past the retries, stands in an empty completion and counts it --
r55's seed-1 chain probe died of a single HTTP 500 among 41k calls."""

from __future__ import annotations

import io
import json
import urllib.error

import probe_xml7 as p7


def _server():
    s = p7.Server.__new__(p7.Server)
    s.url, s.slots, s.failed = "http://127.0.0.1:1", 1, 0
    return s


def test_a_request_that_fails_twice_then_succeeds_returns_the_completion(monkeypatch):
    calls = []

    def fake_urlopen(req, timeout=0):
        calls.append(1)
        if len(calls) < 3:
            raise urllib.error.HTTPError(req.full_url, 500, "Internal Server Error", {}, None)
        return io.BytesIO(json.dumps({"content": " Quartz</species>"}).encode())

    monkeypatch.setattr(p7.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(p7.time, "sleep", lambda s: None)
    s = _server()
    assert s.one("prompt", 8) == p7.clean(" Quartz</species>") and len(calls) == 3 and s.failed == 0


def test_a_request_that_keeps_failing_stands_in_as_empty_and_is_counted(monkeypatch, capsys):
    def fake_urlopen(req, timeout=0):
        raise urllib.error.HTTPError(req.full_url, 500, "Internal Server Error", {}, None)

    monkeypatch.setattr(p7.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(p7.time, "sleep", lambda s: None)
    s = _server()
    assert s.one("prompt", 8) == "" and s.failed == 1
    assert s.generate(["a", "b"], 8) == ["", ""] and s.failed == 3
    assert "failed 3 times" in capsys.readouterr().err
