"""Health must say WHOSE generation it is describing.

WHY. ``GenerationTracker`` is a singleton with ONE ``GenerationStatus`` slot,
and the health endpoint published ``tokens_generated`` / ``generation_active``
/ ``generation_phase`` without ever attributing them. A polling client had no
way to tell its own generation's numbers from whatever the slot happened to
hold — so on 2026-07-28 six agent requests queued behind one orphaned
generation each read the orphan's counter (52,120, reported identically four
times) and cancelled themselves having produced nothing.

The tracker has ALWAYS returned ``request_id`` and ``thinking_complete`` from
``get_status()``. They were simply dropped at the API boundary. These tests pin
the two ends of that wire: the tracker keeps reporting them, and the resolver
maps them onto ``HealthStatus`` — plus the field that lets a client set the id
in the first place.

``thinking_complete`` matters for the same reason in the other direction: a
client that must reason about a large token count needs to know whether it is
looking at 46k tokens of chain-of-thought or 46k tokens of answer.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from conftest import schema_config
from core.generation_tracker import GenerationTracker


class TestTheTrackerReportsIdentity:
    def test_an_active_generation_names_its_request(self):
        t = GenerationTracker()
        t.start(request_id="req-42", prompt_tokens=10)
        t.record_token()
        status = t.get_status()
        assert status["request_id"] == "req-42"
        assert status["generation_active"] is True

    def test_thinking_completion_is_reported_while_active(self):
        """False until the delimiter, True after — the signal that separates
        chain-of-thought volume from answer volume."""
        t = GenerationTracker()
        t.start(request_id="req-42", prompt_tokens=10)
        t.record_token()
        assert t.get_status()["thinking_complete"] is False
        t.mark_thinking_complete()
        assert t.get_status()["thinking_complete"] is True

    def test_an_unlabelled_generation_reports_an_empty_id(self):
        """Not a fabricated one. A client must be able to tell "no identity"
        from "an identity that isn't yours" — matching on a guess is the
        failure this whole change exists to prevent."""
        t = GenerationTracker()
        t.start(prompt_tokens=10)
        assert t.get_status()["request_id"] == ""

    def test_a_new_generation_replaces_the_previous_id(self):
        """The single-slot reset, made explicit: this is exactly why a client
        cannot assume an unattributed snapshot is its own."""
        t = GenerationTracker()
        t.start(request_id="first", prompt_tokens=10)
        t.record_token()
        t.start(request_id="second", prompt_tokens=10)
        assert t.get_status()["request_id"] == "second"


# ── the API surface carries it through ──────────────────────────────────
#
# The fields existed in ``get_status()`` for a long time and never reached a
# client. These guard the boundary that dropped them, by running it. (A
# session turn is labelled with its session id:
# test_text_effort_binding.py::test_a_session_turn_submits_itself_as_one.)

_HEALTH = (
    "{ health { status requestId thinkingComplete tokensGenerated generationPhase } }"
)


def _health(monkeypatch, tracker: GenerationTracker) -> dict:
    """The main schema's health query over a backend that reports ready and
    the given tracker."""
    import asyncio

    import api.graphql_api as gql
    import core.generation_tracker as gt

    monkeypatch.setattr(
        gql,
        "get_health_status",
        lambda: {"status": "ready", "pool_size": 2, "available_instances": 2},
    )
    monkeypatch.setattr(gt, "get_tracker", lambda: tracker)
    result = asyncio.run(gql.schema.execute(_HEALTH))
    assert result.errors is None, result.errors
    return result.data["health"]


def test_health_names_the_generation_and_its_thinking_phase(monkeypatch):
    """A field declared but never populated is silently always-default: how
    ``flash_attn`` and ``batch_size`` were no-ops for weeks."""
    t = GenerationTracker()
    t.start(request_id="req-42", prompt_tokens=10)
    t.record_token()
    assert _health(monkeypatch, t) == {
        "status": "ready",
        "requestId": "req-42",
        "thinkingComplete": False,
        "tokensGenerated": 1,
        "generationPhase": t.get_status()["phase"],
    }
    t.mark_thinking_complete()
    assert _health(monkeypatch, t)["thinkingComplete"] is True


def test_health_with_no_generation_names_none(monkeypatch):
    """Idle: no id (never a fabricated one) and no thinking phase to report."""
    h = _health(monkeypatch, GenerationTracker())
    assert (h["requestId"], h["thinkingComplete"], h["tokensGenerated"]) == (
        "",
        None,
        0,
    )


def test_a_completion_request_reaches_run_completion_with_its_id(
    installed_config, monkeypatch
):
    """Without the input field the id can only ever be empty, and the whole
    identity gate degrades to the fallback path for every request."""
    import asyncio

    import api.graphql_api as gql
    from core.inference import CompletionOutcome

    seen = {}

    async def fake_run_completion(**kwargs):
        seen.update(kwargs)
        return CompletionOutcome(text="hi", tokens_generated=1)

    async def no_remote(request):
        return None

    monkeypatch.setattr(gql, "run_completion", fake_run_completion)
    monkeypatch.setattr(gql, "_serve_remote_if_routed", no_remote)
    request = gql.CompletionRequest(prompt="p", request_id="req-7")
    asyncio.run(gql.Query().completion(request=request))
    assert seen["request_id"] == "req-7"


@pytest.mark.parametrize("given, published", [("req-7", "req-7"), (None, "")])
def test_run_completion_hands_the_id_to_the_backend(monkeypatch, given, published):
    """The thread has to reach the backend option the tracker reads
    (``GenerateOptions.request_id``); an accepted-but-dropped parameter looks
    identical from the API and reports nothing. No id is published as ""."""
    import asyncio

    import core.inference as inference

    calls: list = []

    class _Backend:
        config = schema_config(
            model=SimpleNamespace(family="chatml", n_ctx=100_000, flow_kv_cache=False),
            generation=SimpleNamespace(
                max_tokens_default=64, temperature_default=0.5, temperature_floor=None
            ),
        )

        async def acquire_instance(self, persona=None):
            return self  # the double is its own seat

        async def release_instance(self, instance):
            pass

        async def generate_async(self, **kwargs):
            calls.append(kwargs["options"])
            return "yes"

    backend = _Backend()

    async def get_backend(model=None):
        return backend

    monkeypatch.setattr(inference, "config", backend.config)
    monkeypatch.setattr(inference, "_get_backend", get_backend)
    monkeypatch.setattr(
        inference.static_tokens_manager, "get_static_tokens", lambda: [1, 2]
    )
    monkeypatch.setattr(inference, "get_cached_tokenizer", lambda: None)
    monkeypatch.setattr(inference, "build_full_prompt", lambda *a, **k: [3, 4])
    monkeypatch.setattr(inference, "log_interaction", lambda **kw: None)
    monkeypatch.setattr(inference, "_strip_delimiter", lambda text, **k: text)
    asyncio.run(inference.run_completion("q", request_id=given))
    assert [c.request_id for c in calls] == [published]
