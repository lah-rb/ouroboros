#!/usr/bin/env python3
"""
Backend Factory

Creates and holds the process's one llama.cpp backend, and refuses a second
one after a teardown that failed.

``initialize_backend_async`` **awaits** ``backend.initialize()`` and only
sets the global ``_backend_instance`` once the backend is ready to serve,
so no request can arrive before a seat exists.
"""

import logging
from typing import Any, Optional

from inference.attention_record import Asker

from .llama_cpp_backend import LlamaCppBackend

log = logging.getLogger("llm-mvp")

# Global backend instance
_backend_instance: Optional[LlamaCppBackend] = None

# Who this process is: a server until it says otherwise, once, before its first
# backend. A process-wide fact, so a gate's swap, its secondaries and its lazily
# made primary are the gate's too.
_asker: Asker = Asker.SERVER


def this_process_is_a_gate() -> None:
    """Said by a tool that loads a bundle to measure it (the parity gate, the
    slot sweep, the session-history gate, the draft scheme, a rung of the
    context probe): an attention nobody has proven on the bundle is then a
    line in its log and no refusal (the operator, 2026-12-25: "Exempt, with a
    notice"). Never by anything that serves."""
    global _asker
    _asker = Asker.GATE


# Set when a backend teardown raised. The C-level contexts (and their WIRED
# GPU memory) may still be allocated, and the global reference is the only
# handle that can reach them — so teardown deliberately does NOT clear it on
# failure, and initialization refuses to build a second pool on top.
#
# Nulling the global in a `finally` would let a shutdown that threw partway
# (refresh loop, seat reaper, decode thread, the vision contexts, then the
# primary — any one of them) orphan everything it had not yet freed, and the
# next initialize would allocate a second full backend on top. On a 128GB
# unified-memory machine that is the reboot class this codebase has already
# paid for three times, and it would happen once per model swap.
_teardown_failed: bool = False


def _mark_teardown_failed(exc: BaseException) -> None:
    global _teardown_failed
    _teardown_failed = True
    log.error(
        "❌ Backend shutdown FAILED (%s) — keeping the global reference so a "
        "second pool is not allocated over orphaned contexts. This process "
        "cannot safely re-initialize; restart it.",
        exc,
    )


def teardown_failed() -> bool:
    """True when a previous shutdown raised and resources may be orphaned."""
    return _teardown_failed


def _reset_teardown_state() -> None:
    """Clear the failure latch and the stale reference. For tests, and for an
    operator who has independently confirmed the resources were reclaimed."""
    global _teardown_failed, _backend_instance
    _teardown_failed = False
    _backend_instance = None


def create_backend(
    config: Any, *, primary: bool = False, resident_name: str = ""
) -> LlamaCppBackend:
    """
    Create a llama.cpp backend instance.

    Args:
        config: The application configuration
        primary: the process's primary model, the one sessions are served on
            (initialize_backend_async); False for a secondary
            (core/resident_models.load)
        resident_name: a secondary's registry name, the one requests name it
            by; its engine serves under it (LlamaCppBackend.served_name)

    Returns:
        Configured LlamaCppBackend instance
    """
    log.info("🔧 Creating llama.cpp backend")
    return LlamaCppBackend(
        config, primary=primary, resident_name=resident_name, asker=_asker
    )


def get_backend() -> Optional[LlamaCppBackend]:
    """
    Get the global backend instance.

    Returns:
        The current backend instance, or None if not initialized
    """
    return _backend_instance


def set_backend(backend: LlamaCppBackend) -> None:
    """
    Set the global backend instance.

    Args:
        backend: The backend instance to set as global
    """
    global _backend_instance
    _backend_instance = backend
    log.info(f"✅ Global backend set to: {backend.backend_name}")


async def initialize_backend_async(config: Any) -> LlamaCppBackend:
    """
    Initialize and set the global backend.

    It **awaits** ``backend.initialize()`` so the engine is fully warmed
    up before the global reference is published and the server starts
    accepting traffic.

    Args:
        config: The application configuration

    Returns:
        The initialized backend instance
    """
    global _backend_instance

    if _teardown_failed:
        raise RuntimeError(
            "backend teardown previously FAILED — C contexts and their wired "
            "GPU memory may still be allocated. Initializing now would stack a "
            "second full backend on top of them. Restart the process."
        )

    # If backend already initialized, reuse it
    if _backend_instance is not None:
        log.info("✅ Backend already initialized, reusing existing instance")
        return _backend_instance

    # Create and initialize new backend: the primary, which hosts the sessions
    backend = create_backend(config, primary=True)

    # Await initialization — the backend is ready to serve when this returns.
    await backend.initialize()

    # Only publish the global reference *after* init succeeds.
    _backend_instance = backend
    return backend


async def shutdown_backend_async() -> None:
    """
    Shutdown the global backend.

    Awaits the backend's ``shutdown()`` coroutine so that all
    C-level resources are freed before the function returns.
    """
    global _backend_instance

    if _backend_instance is not None:
        log.info(f"🧹 Shutting down backend: {_backend_instance.backend_name}")
        try:
            await _backend_instance.shutdown()
        except Exception as exc:
            _mark_teardown_failed(exc)
            return  # keep the reference — see _mark_teardown_failed
        _backend_instance = None
