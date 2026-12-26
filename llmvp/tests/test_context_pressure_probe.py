"""dev/context_pressure_probe.py stops only what it started: its own request.

The probe measures a live server it did not start. Until 2026-12-21 its wired-memory ceiling ran
`pkill -KILL -f api/main.py`, which reaches any LLMVP on the machine (the Mac's website server among them); no
process is looked up by name on these machines. It now abandons the request it has in flight (the server retires a
non-streaming completion whose client disconnects) and aborts its fill. Nothing is signalled for real; the
connection test uses a socket on 127.0.0.1.
"""

from __future__ import annotations

import importlib.util
import os
import socket
import sys
import threading
import time
from pathlib import Path

import pytest

_PROBE = Path(__file__).resolve().parents[2] / "dev" / "context_pressure_probe.py"


@pytest.fixture(scope="module")
def cpp():
    spec = importlib.util.spec_from_file_location("context_pressure_probe", _PROBE)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    yield module
    sys.modules.pop(spec.name, None)


@pytest.fixture
def no_signals(monkeypatch, cpp):
    """Any process lookup or signal fails the test."""

    def refuse(*a, **k):
        raise AssertionError(f"signalled or looked up a process: {a}")

    monkeypatch.setattr(cpp.subprocess, "run", refuse)
    monkeypatch.setattr(os, "kill", refuse)
    monkeypatch.setattr(os, "killpg", refuse)


def test_the_ceiling_abandons_the_probes_own_request_and_signals_nothing(
    cpp, monkeypatch, no_signals
):
    monkeypatch.setattr(cpp, "wired_gb", lambda: 120.0)
    request = cpp.Request()
    sampler = cpp.WiredSampler(105.0, request)
    sampler.run()
    assert sampler.tripped and request.abandoned
    assert sampler.peak == 120.0


def test_under_the_ceiling_nothing_is_abandoned(cpp, monkeypatch, no_signals):
    request = cpp.Request()
    sampler = cpp.WiredSampler(105.0, request)
    readings = iter([50.0, 60.0])

    def wired():
        try:
            return next(readings)
        except StopIteration:
            sampler._halt.set()
            return 60.0

    monkeypatch.setattr(cpp, "wired_gb", wired)
    monkeypatch.setattr(cpp.time, "sleep", lambda s: None)
    sampler.run()
    assert not sampler.tripped and not request.abandoned
    assert sampler.peak == 60.0


def test_abandon_ends_the_request_in_flight(cpp, monkeypatch):
    """A server that takes the request and never answers: abandon() from another thread ends the probe's read at
    once, and the server sees its client go."""
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    monkeypatch.setattr(cpp, "HOST", "127.0.0.1")
    monkeypatch.setattr(cpp, "PORT", server.getsockname()[1])
    request = cpp.Request()
    got: dict = {}

    def post():
        try:
            request.post("{ health { status } }", timeout=30)
        except Exception as exc:  # noqa: BLE001 -- the read the abandon ends
            got["error"] = exc

    thread = threading.Thread(target=post)
    thread.start()
    conn, _ = server.accept()
    try:
        # the request's first bytes: it comes in pieces (http.client sends the head, then the body), and how many
        # have arrived when the server reads is a race. Until 2026-12-26 this read "the request" in one recv and
        # took the next byte for the client's end: under load that byte was the body's first, b"{".
        conn.recv(16)
        t0 = time.monotonic()
        request.abandon()
        thread.join(timeout=5)
        assert not thread.is_alive() and "error" in got
        assert time.monotonic() - t0 < 5
        conn.settimeout(5)
        while conn.recv(
            65536
        ):  # what was left of the request, then the server's side: its client is gone
            pass
    finally:
        conn.close()
        server.close()


def test_abandon_with_nothing_in_flight_is_harmless(cpp):
    request = cpp.Request()
    request.abandon()
    assert request.abandoned
