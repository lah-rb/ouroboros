#!/usr/bin/env python3
"""
Shared Lifecycle Management

The server's startup and shutdown (initialize_server_async,
shutdown_server_async), for both the GraphQL app and the REST shim; async,
so that ``await`` propagates under uvicorn.
"""

import logging

# Local imports
from core.config import get_config
from inference.backends.factory import (
    initialize_backend_async,
    shutdown_backend_async,
)
from preprocessing.static_tokens import manager as static_tokens_manager

log = logging.getLogger("llm-mvp")

# Module-level flag — set by the CLI before uvicorn spawns the app.
# The startup event reads this since uvicorn doesn't provide a way
# to pass parameters to ASGI app startup events.
_skip_knowledge: bool = False


def set_skip_knowledge(skip: bool) -> None:
    """Set the skip-knowledge flag (called from CLI before server start).

    When active, the server's head is the bare one: the format's system block
    (system role, identity, reasoning mode) without the SOUL.md persona or
    tools, built by the one head builder (preprocessing/builder.py
    build_static_tokens, bare=True) and held in memory. This lets
    ``--collect-training`` capture raw model output without persona
    contamination while retaining correct format structure.
    """
    global _skip_knowledge
    _skip_knowledge = skip


async def initialize_server_async(skip_knowledge: bool | None = None) -> None:
    """
    Initialize server resources on startup (async version).

    This coroutine **awaits** backend initialization so the pool
    is fully warmed up before the function returns — no requests
    can sneak through before the backend is ready.

    Args:
        skip_knowledge: If True, build minimal static tokens without
                        SOUL.md persona or tools. Defaults to the
                        module-level flag set by ``set_skip_knowledge()``.

    Raises:
        RuntimeError: If initialization fails
    """
    try:
        # First line of the boot record, because it is the one that says WHICH
        # config this is. load_config runs at module import — before
        # logging.basicConfig — so its own emission is swallowed; this is where
        # it actually reaches the log an operator reads.
        from core.config import describe_resolution

        if (_inherit := describe_resolution()) is not None:
            log.info(_inherit)

        skip = skip_knowledge if skip_knowledge is not None else _skip_knowledge

        if skip:
            # The bare head (format wrapper only), built in memory.
            try:
                from preprocessing.builder import build_static_tokens

                bare_tokens = build_static_tokens(
                    get_config(), emit=log.info, bare=True
                )
                static_tokens_manager.set_built("default", bare_tokens)
                log.info(
                    "✅ Loaded bare static prefix: %d tokens " "(no persona/tools)",
                    len(bare_tokens),
                )
            except Exception as exc:
                log.warning("⚠️ Could not build bare static prefix: %s", exc)
                log.info("📝 Running with empty static context")
        else:
            # A head that cannot be loaded stops the boot here, the first
            # place it is known (a configured persona file that is missing is
            # refused, naming the file: preprocessing/builder.py). Until
            # 2026-12-13 this caught the failure and logged "running in
            # lightweight mode without static knowledge", a mode that does
            # not exist: the backend pins every persona's head through the
            # same load, which raised again, so the operator read a false
            # mode before the real error.
            static_tokens_manager.load_static_buffer()
            tokens = static_tokens_manager.get_static_tokens()
            log.info(f"✅ Loaded {len(tokens)} static tokens")

        # Read and store GGUF metadata for runtime use.
        try:
            from inference.metadata import (
                read_metadata,
                set_model_metadata,
                get_model_metadata,
                log_metadata,
                log_metadata_vs_config,
            )

            if get_model_metadata() is None:
                from inference.tokenizer import create_tokenizer

                tokenizer = create_tokenizer()
                metadata = read_metadata(tokenizer)
                set_model_metadata(metadata)
                log_metadata(metadata)
                log_metadata_vs_config(metadata)
        except Exception as exc:
            log.warning("⚠️ Could not read GGUF metadata: %s", exc)

        # Initialize backend — awaits until pool is fully ready.
        backend = await initialize_backend_async(get_config())
        log.info(f"✅ Backend initialized: {backend.backend_name}")

        log.info("🚀 Server initialized successfully")

    except Exception as exc:
        log.error(f"❌ Startup failed: {exc}")
        raise


async def shutdown_server_async() -> None:
    """
    Clean up server resources on shutdown (async version).

    Awaits backend shutdown so all C-level resources are freed
    before the function returns.
    """
    try:
        # Hot SECONDARIES first, while the process is still alive to report a
        # failure. They hold their own contexts and wired GPU memory; tearing
        # the primary down first would leave them orphaned with no handle.
        from core import resident_models

        await resident_models.shutdown_all()

        # Shutdown backend — awaits until cleanup is complete.
        await shutdown_backend_async()
        log.info("✅ Backend shutdown complete")

        static_tokens_manager.cleanup()

        log.info("🗑️ Server shutdown complete")

    except Exception as exc:
        log.error(f"⚠️ Error during shutdown: {exc}")
