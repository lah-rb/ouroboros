"""The public stream over a real web socket (graphql-transport-ws), as the
site reads it.

test_public_face.py drives the resolver directly. These run the schema
behind strawberry's router on a socket: what the site gets is the notices
while the model is silent (a seat awaited, thinking, a card looked up) and
the answer after them, and a `complete` sent while the model is silent
closes the stream beneath. The model is a script.
"""

from __future__ import annotations

import asyncio
import threading
import time

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from strawberry.fastapi import GraphQLRouter
from strawberry.subscriptions import GRAPHQL_TRANSPORT_WS_PROTOCOL

import core.inference as inference
from api import public_face

_QUERY = (
    'subscription { streamCompletion(request: { prompt: "Can the Raven fly?" }, '
    "useTools: true) { text isComplete notice } }"
)


@pytest.fixture
def client(installed_config):
    app = FastAPI()
    app.include_router(
        GraphQLRouter(
            public_face.build_schema(installed_config.graphql),
            path="/graphql",
            graphql_ide=None,
            subscription_protocols=[GRAPHQL_TRANSPORT_WS_PROTOCOL],
        )
    )
    with TestClient(app) as test_client:
        yield test_client


def _open(client):
    ws = client.websocket_connect("/graphql", subprotocols=["graphql-transport-ws"])
    socket = ws.__enter__()
    socket.send_json({"type": "connection_init"})
    assert socket.receive_json()["type"] == "connection_ack"
    socket.send_json({"id": "1", "type": "subscribe", "payload": {"query": _QUERY}})
    return ws, socket


def _next(socket) -> dict:
    msg = socket.receive_json()
    assert msg["type"] == "next", msg
    return msg["payload"]["data"]["streamCompletion"]


def test_the_site_hears_the_stages_then_the_answer(client, monkeypatch):
    async def model(**kwargs):
        times = kwargs["times"]
        times.stage("asking", outlook="full")
        await asyncio.sleep(0.05)  # every seat busy
        times.seat_taken(object(), 0.05)
        await asyncio.sleep(0.05)  # thinking
        yield ("Let me check. ", False)
        times.stage("tool", tool="card_lookup", notice="Looking up Raven...")
        await asyncio.sleep(0.05)  # reading the card
        yield ("It flies 3.", False)
        yield ("", True)

    monkeypatch.setattr(inference, "stream_tool_completion", model)
    ws, socket = _open(client)
    try:
        got = []
        while True:
            chunk = _next(socket)
            got.append(chunk["notice"] or chunk["text"])
            if chunk["isComplete"]:
                break
        assert got == [
            public_face.WAITING,
            public_face.THINKING,
            "Let me check. ",
            "Looking up Raven...",
            "It flies 3.",
            "",
        ]
        assert socket.receive_json()["type"] == "complete"
    finally:
        ws.__exit__(None, None, None)


def test_a_complete_while_the_model_is_silent_closes_the_stream(client, monkeypatch):
    closed = threading.Event()

    async def model(**kwargs):
        try:
            kwargs["times"].seat_taken(object(), 0.0)
            while True:
                await asyncio.sleep(0.01)  # thinking, forever
            yield ("never", False)
        finally:
            closed.set()

    monkeypatch.setattr(inference, "stream_tool_completion", model)
    ws, socket = _open(client)
    try:
        assert _next(socket)["notice"] == public_face.THINKING
        socket.send_json({"id": "1", "type": "complete"})
        assert closed.wait(timeout=5), "the stream was left running"
    finally:
        ws.__exit__(None, None, None)


def test_a_socket_closed_while_the_model_is_silent_closes_the_stream(
    client, monkeypatch
):
    closed = threading.Event()

    async def model(**kwargs):
        try:
            kwargs["times"].seat_taken(object(), 0.0)
            while True:
                await asyncio.sleep(0.01)
            yield ("never", False)
        finally:
            closed.set()

    monkeypatch.setattr(inference, "stream_tool_completion", model)
    ws, socket = _open(client)
    assert _next(socket)["notice"] == public_face.THINKING
    ws.__exit__(None, None, None)  # the phone lost its connection
    deadline = time.monotonic() + 5
    while not closed.is_set() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert closed.is_set(), "the stream was left running"
