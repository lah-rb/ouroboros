"""Strict model routing for hot secondaries (Phase 2b).

THE FAILURE THIS GUARDS. ``resolve_local_backend`` returning None means
"serve with the primary". If an unknown, unloaded, or cosmetic model name
also returned None, a request naming model X would be answered by model Y,
correctly formatted, with no error at any layer — the silent-wrong-output
class. Every negative case here asserts a RAISE, not a fallback.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core import remote_router, resident_models  # noqa: E402


@pytest.fixture(autouse=True)
def clean():
    resident_models._reset_for_tests()
    yield
    resident_models._reset_for_tests()


def _registry(monkeypatch, active="primary", known=("primary", "secondary")):
    """Patch ATTRIBUTES on the real module, not sys.modules.

    ``from core import model_registry`` inside a function reads the attribute
    off the already-imported ``core`` package — it never re-consults
    ``sys.modules["core.model_registry"]``. Replacing that key looks like it
    works and silently does nothing, which is how the first version of these
    tests "passed" against unpatched code.
    """
    from core import model_registry

    monkeypatch.setattr(model_registry, "active_name", lambda: active)
    monkeypatch.setattr(
        model_registry,
        "list_models",
        lambda: [types.SimpleNamespace(name=n) for n in known],
    )


def _make_hot(name, backend=None):
    entry = resident_models.ResidentEntry(
        name=name,
        backend=backend or object(),
        config=None,
        footprint_bytes=1,
        footprint_by_device={0: 1},
    )
    resident_models._registry.entries[name] = entry
    return entry.backend


def test_empty_model_means_primary(monkeypatch):
    _registry(monkeypatch)
    assert remote_router.resolve_local_backend(None) is None
    assert remote_router.resolve_local_backend("") is None


def test_active_name_means_primary(monkeypatch):
    _registry(monkeypatch)
    assert remote_router.resolve_local_backend("primary") is None


def test_hot_secondary_returns_its_backend(monkeypatch):
    _registry(monkeypatch)
    monkeypatch.setattr(remote_router, "get_adapter", lambda n: None)
    sentinel = object()
    _make_hot("secondary", sentinel)
    assert remote_router.resolve_local_backend("secondary") is sentinel


def test_known_but_cold_raises_not_falls_back(monkeypatch):
    """The whole point: a config that exists but is not hot must NOT be
    quietly answered by the primary."""
    _registry(monkeypatch)
    monkeypatch.setattr(remote_router, "get_adapter", lambda n: None)
    with pytest.raises(remote_router.InactiveLocalModel, match="loadModel"):
        remote_router.resolve_local_backend("secondary")


def test_unknown_name_raises_keyerror(monkeypatch):
    _registry(monkeypatch)
    monkeypatch.setattr(remote_router, "get_adapter", lambda n: None)
    with pytest.raises(KeyError):
        remote_router.resolve_local_backend("PaddleOCR-VL-1.6")


def test_remote_entry_on_a_local_path_raises(monkeypatch):
    """A remote entry cannot serve vision/sessions — say so rather than
    handing the request to the primary."""
    _registry(monkeypatch)
    monkeypatch.setattr(remote_router, "get_adapter", lambda n: ("cfg", "adapter"))
    with pytest.raises(remote_router.InactiveLocalModel, match="REMOTE"):
        remote_router.resolve_local_backend("boss-claude")


# ── resolve_route: hot secondaries are LOCAL, not an error ────────────


def test_resolve_route_treats_hot_secondary_as_local(monkeypatch):
    _registry(monkeypatch)
    monkeypatch.setattr(remote_router, "get_adapter", lambda n: None)
    _make_hot("secondary")
    assert remote_router.resolve_route("secondary") is None


def test_resolve_route_still_rejects_cold_local(monkeypatch):
    _registry(monkeypatch)
    monkeypatch.setattr(remote_router, "get_adapter", lambda n: None)
    with pytest.raises(remote_router.InactiveLocalModel):
        remote_router.resolve_route("secondary")


def test_resolve_route_still_routes_remote(monkeypatch):
    _registry(monkeypatch)
    monkeypatch.setattr(remote_router, "get_adapter", lambda n: ("cfg", "adapter"))
    assert remote_router.resolve_route("boss") == ("cfg", "adapter")


# ── _get_backend dispatch ─────────────────────────────────────────────


def test_get_backend_returns_secondary_when_named(monkeypatch):
    import asyncio

    from core import inference

    _registry(monkeypatch)
    monkeypatch.setattr(remote_router, "get_adapter", lambda n: None)
    sentinel = object()
    _make_hot("secondary", sentinel)
    assert asyncio.run(inference._get_backend("secondary")) is sentinel


def test_get_backend_unnamed_is_untouched(monkeypatch):
    """The eight pre-existing call sites pass nothing and must keep their
    exact behaviour — the primary, via the factory."""
    import asyncio

    from core import inference

    primary = object()
    monkeypatch.setattr(inference, "get_backend", lambda: primary)
    assert asyncio.run(inference._get_backend()) is primary


# ── a deliberate unload sticks (2026-12-21) ──────────────────────────
#
# A request naming a model unloadModel took down is MODEL_UNLOADED, not the
# MODEL_NOT_LOADED the OCR recognizer reads as "cold after a restart" and loads
# back (which undid the unload). A loadModel naming it ends that; a restart
# (a fresh registry) forgets it.


class _Backend:
    def __init__(self):
        self.shut = 0

    async def shutdown(self):
        self.shut += 1


def _unloaded(monkeypatch, name="secondary"):
    import asyncio

    _registry(monkeypatch)
    monkeypatch.setattr(remote_router, "get_adapter", lambda n: None)
    _make_hot(name, _Backend())
    asyncio.run(resident_models.unload(name))


@pytest.mark.parametrize(
    "resolve", ["resolve_route", "resolve_local_backend"], ids=["route", "backend"]
)
def test_a_deliberately_unloaded_model_is_refused_model_unloaded(monkeypatch, resolve):
    from core.errors import MODEL_UNLOADED, ModelUnloaded

    _unloaded(monkeypatch)
    with pytest.raises(ModelUnloaded) as refused:
        getattr(remote_router, resolve)("secondary")
    assert refused.value.extensions == {"code": MODEL_UNLOADED, "model": "secondary"}


@pytest.mark.parametrize(
    "resolve", ["resolve_route", "resolve_local_backend"], ids=["route", "backend"]
)
def test_a_model_never_loaded_or_cold_after_a_restart_is_still_model_not_loaded(
    monkeypatch, resolve
):
    from core.errors import MODEL_NOT_LOADED

    _unloaded(monkeypatch)
    resident_models._reset_for_tests()  # the restart: a fresh registry
    _registry(monkeypatch)
    with pytest.raises(remote_router.InactiveLocalModel) as refused:
        getattr(remote_router, resolve)("secondary")
    assert refused.value.extensions["code"] == MODEL_NOT_LOADED


def test_a_load_ends_the_unload_and_a_stop_is_not_an_unload(monkeypatch):
    """loadModel naming it clears the mark, whatever comes of the load; the
    server stopping (shutdown_all) takes secondaries down without marking
    them: they are merely cold after the restart."""
    import asyncio

    _unloaded(monkeypatch)
    assert resident_models.was_unloaded("secondary")

    import core.config

    monkeypatch.setattr(core.config, "load_named_config", lambda n, **kw: object())
    monkeypatch.setattr(resident_models, "admission_check", lambda c: (False, "no", {}))
    with pytest.raises(MemoryError):
        asyncio.run(resident_models.load("secondary"))
    assert not resident_models.was_unloaded("secondary")

    _make_hot("other", _Backend())
    asyncio.run(resident_models.shutdown_all())
    assert not resident_models.was_unloaded("other")
    assert resident_models.list_resident() == []


def test_the_engines_answer_follows_why_it_went(monkeypatch):
    """gone_error: the work in flight on a secondary's engine (and a request
    reaching its backend afterwards) is MODEL_UNLOADED after unloadModel,
    MODEL_NOT_LOADED when the server stops."""
    from core.errors import ModelStopped, ModelUnloaded
    from inference.batched_engine import shutdown_error

    _unloaded(monkeypatch)
    assert isinstance(shutdown_error("secondary"), ModelUnloaded)
    assert isinstance(shutdown_error("never-unloaded"), ModelStopped)
