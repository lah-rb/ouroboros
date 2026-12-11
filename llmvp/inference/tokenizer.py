#!/usr/bin/env python3
"""
Tokenizer Utilities

This module provides helper functions for tokenization and detokenization.
Now supports both llama.cpp and MLC backends.
"""

import threading
from pathlib import Path
from typing import List, Optional, Any

# Local imports
from core.config import get_config

# Tokenizer cache KEYED BY MODEL PATH (thread-safe init). Keying — not a
# single slot — makes correctness across model swaps structural: a new
# active model resolves to a new key, so no reset choreography can be
# forgotten (Phase 2a of MULTI_MODEL_PLAN.md).
_tokenizer_cache: dict = {}
_tokenizer_lock = threading.Lock()


def _is_mlc_model(path: str) -> bool:
    """Check if the model path is an MLC model (directory with shards)."""
    path_obj = Path(path)
    if path_obj.is_dir():
        # Check for MLC-specific files
        return (path_obj / "mlc-chat-config.json").exists()
    return False


def _create_llama_tokenizer(config):
    """Create a llama.cpp tokenizer for GGUF models (a vocab-only Llama on the process's binding)."""
    from inference.llama_compat import llama_class

    Llama = llama_class()
    overrides = getattr(config.model, "kv_overrides", None)
    return Llama(
        model_path=str(config.model.path),
        n_ctx=4096,
        n_gpu_layers=-1,
        vocab_only=True,
        verbose=False,
        **({"kv_overrides": dict(overrides)} if overrides else {}),
    )


def _create_mlc_tokenizer(config):
    """Create an MLC tokenizer using transformers."""
    try:
        from transformers import AutoTokenizer

        model_path = str(config.model.path)

        # For MLC models, try to load tokenizer from the model directory
        # or from the base HuggingFace model
        try:
            # First try loading from the local MLC model directory
            return AutoTokenizer.from_pretrained(model_path)
        except Exception:
            # If that fails, try to infer from model name
            # MLC models often have names like "gemma-3-1b-it-q4f32_1-MLC"
            # We need to find the base model name
            model_name = Path(model_path).name

            # Common patterns to try
            base_models = {
                "gemma": "google/gemma-3-1b-it",
                "llama": "meta-llama/Llama-3.2-1B-Instruct",
                "qwen": "Qwen/Qwen2.5-1.5B-Instruct",
            }

            for key, base_model in base_models.items():
                if key in model_name.lower():
                    return AutoTokenizer.from_pretrained(base_model)

            # Fallback: try to load from the path anyway
            return AutoTokenizer.from_pretrained(model_path)
    except ImportError as exc:
        raise ImportError(
            "transformers package required for MLC tokenizer. "
            "Install with: uv add transformers"
        ) from exc


def reset_tokenizer_cache() -> None:
    """Drop cached tokenizers (memory hygiene on swap — correctness no
    longer depends on this; the cache is keyed by model path)."""
    with _tokenizer_lock:
        _tokenizer_cache.clear()


def get_cached_tokenizer(config: Optional[Any] = None) -> Any:
    """
    Get a cached tokenizer for ``config`` (the ACTIVE model when None).

    Creates the tokenizer on first call per model path and reuses it.
    The backend-delegating wrapper is only valid for the ACTIVE model —
    ``get_backend()`` resolves to the active backend, so handing the wrapper
    to any other config would tokenize with the wrong model's vocab (the
    2026-08-15 paddle warm-up defect: muse's BOS 200000 fed into paddle's
    103,424-token vocab). Non-active configs get a real vocab_only tokenizer
    keyed by their own model path.

    Returns:
        Tokenizer instance (ouro_llama's compat Llama or transformers.AutoTokenizer)
    """
    active = get_config()
    cfg = config if config is not None else active
    key = str(cfg.model.path)

    cached = _tokenizer_cache.get(key)
    if cached is not None:
        return cached

    with _tokenizer_lock:
        # Double-check pattern to avoid race conditions
        cached = _tokenizer_cache.get(key)
        if cached is not None:
            return cached

        # Import here to avoid circular imports
        from inference.backends.factory import get_backend

        is_active = key == str(active.model.path)
        backend = get_backend() if is_active else None

        # Use backend's tokenizer method if available (active model only)
        if backend is not None and hasattr(backend, "tokenize"):
            tokenizer = _BackendTokenizerWrapper()
        elif _is_mlc_model(cfg.model.path):
            tokenizer = _create_mlc_tokenizer(cfg)
        else:
            tokenizer = _create_llama_tokenizer(cfg)

        _tokenizer_cache[key] = tokenizer
        return tokenizer


class _BackendTokenizerWrapper:
    """
    Wrapper to make backend tokenizer compatible with llama.cpp interface.

    Resolves the backend at CALL time (never pins the instance): a cached
    wrapper must not keep a torn-down backend alive across an A->B->A
    swap cycle, and the live backend is always the right one for the
    active model the cache key selected.
    """

    @property
    def backend(self):
        from inference.backends.factory import get_backend

        backend = get_backend()
        if backend is None:
            raise RuntimeError("no backend resident (mid-swap?) — retry shortly")
        return backend

    def tokenize(
        self, text: bytes, add_bos: bool = False, special: bool = False
    ) -> List[int]:
        """Tokenize text (bytes to match llama.cpp interface)."""
        text_str = text.decode("utf-8") if isinstance(text, bytes) else text
        return self.backend.tokenize(text_str, special=special)

    def detokenize(self, ids: List[int]) -> bytes:
        """Detokenize IDs (returns bytes to match llama.cpp interface)."""
        text = self.backend.detokenize(ids)
        return text.encode("utf-8") if isinstance(text, str) else text

    def n_vocab(self) -> int:
        """Vocab size of the backend's primary model (0 if unavailable)."""
        inst = getattr(self.backend, "_primary_instance", None)
        try:
            return int(inst.n_vocab()) if inst is not None else 0
        except Exception:
            return 0


def create_tokenizer(config: Optional[Any] = None) -> Any:
    """
    Create a tokenizer instance for ``config`` (ACTIVE model when None).

    Thin alias for get_cached_tokenizer() — the live entry point for
    lifecycle/preprocessing callers (not deprecated; it always returns the
    process-wide cached tokenizer).

    Returns:
        Tokenizer instance
    """
    return get_cached_tokenizer(config)


def tokenize_text(
    tokenizer: Any, text: str, add_bos: bool = False, special: bool = False
) -> List[int]:
    """
    Tokenize text using the provided tokenizer.

    Args:
        tokenizer: Tokenizer instance (ouro_llama's compat Llama or transformers tokenizer)
        text: Text to tokenize
        add_bos: If True, prepend the BOS token. Should be True when
                 tokenizing the static prefix (system prompt) since
                 the model expects BOS as the very first token.
        special: If True, parse special-token strings (e.g. ``<|im_end|>``)
                 as their canonical single special tokens. Use True ONLY for
                 trusted structural framing produced by the renderer; use
                 False for user/model content so embedded special-token
                 strings stay literal text and cannot forge a turn boundary.
                 Prefer ``tokenize_segments`` which sets this per segment.

    Returns:
        List[int]: Token IDs
    """
    # Handle different tokenizer interfaces
    if hasattr(tokenizer, "tokenize"):
        # llama.cpp interface
        try:
            return tokenizer.tokenize(
                text.encode("utf-8"), add_bos=add_bos, special=special
            )
        except TypeError:
            # Backend wrapper / older signature without ``special``.
            return tokenizer.tokenize(text.encode("utf-8"), add_bos=add_bos)
    elif hasattr(tokenizer, "encode"):
        # transformers interface
        return tokenizer.encode(text, add_special_tokens=add_bos)
    else:
        raise ValueError(f"Unknown tokenizer type: {type(tokenizer)}")


def tokenize_segments(
    tokenizer: Any,
    segments: List[tuple],
    add_bos: bool = False,
) -> List[int]:
    """Tokenize a list of (text, is_framing) segments.

    Framing segments (is_framing=True) are tokenized with special-token
    parsing on; content segments (is_framing=False) are tokenized as plain
    text. This keeps structural tokens canonical (single special tokens, the
    in-distribution form the model was trained on) while ensuring untrusted
    content cannot inject control tokens. ``add_bos`` applies to the first
    non-empty segment only.

    Args:
        tokenizer: Tokenizer instance.
        segments: List of (text, is_framing) tuples from the renderer's
                  ``*_segments`` methods.
        add_bos: Prepend BOS to the very first emitted token.

    Returns:
        List[int]: Concatenated token IDs.
    """
    ids: List[int] = []
    first = True
    for text, is_framing in segments:
        if not text:
            continue
        ids.extend(
            tokenize_text(
                tokenizer, text, add_bos=(add_bos and first), special=is_framing
            )
        )
        first = False
    return ids


def detokenize(tokenizer: Any, ids: List[int]) -> str:
    """
    Convert token IDs back to text.

    Args:
        tokenizer: Tokenizer instance
        ids: Token IDs to convert

    Returns:
        str: Detokenized text
    """
    # Handle different tokenizer interfaces
    if hasattr(tokenizer, "detokenize"):
        # llama.cpp interface
        result = tokenizer.detokenize(ids)
        return (
            result.decode("utf-8", errors="replace")
            if isinstance(result, bytes)
            else result
        )
    elif hasattr(tokenizer, "decode"):
        # transformers interface
        return tokenizer.decode(ids, skip_special_tokens=True)
    else:
        raise ValueError(f"Unknown tokenizer type: {type(tokenizer)}")


def build_full_prompt(user_prompt: str, tokenizer: Any, effort=None) -> List[int]:
    """
    Build the dynamic portion of a prompt (user turn + generation prompt).

    The static prefix (system block + developer block) is NOT included —
    it comes from the pre-compiled token buffer.  This function only
    produces the per-request dynamic tokens.

    Args:
        user_prompt: User's input text
        tokenizer: Tokenizer instance for tokenization
        effort: Per-request effort (0-100, None = the config's default) —
            its resolved point's ``think`` is the think GATE (gemma's 0
            pre-closes the channel; deepseek41's 0 prefills the close tag)

    Returns:
        List[int]: Tokenized dynamic prompt
    """
    from core.config import get_config
    from formats.registry import get_renderer

    renderer = get_renderer(get_config().model.family)
    segments = renderer.render_user_segments(
        user_prompt
    ) + renderer.render_generation_prompt_segments(effort)

    return tokenize_segments(tokenizer, segments)


def flow_head_tokens(
    static_prefix: str, tokenizer: Any, confirm_with: Optional[List[int]] = None
) -> List[int]:
    """The leading tokens of a rendered ``static_prefix`` that are STABLE regardless
    of what text follows it — the pinnable flow head, boundary-merge robust.

    Renders ``static_prefix`` with two different tails and keeps their common token
    prefix; if ``confirm_with`` (a third real render, e.g. ``static_prefix + prompt``)
    is given it must agree too, tightening the boundary. Shared by the stateless flow
    cache (run_completion) and the resident session flow-fork so both pin the exact
    same head for a given flow.
    """
    p1 = build_full_prompt(static_prefix + "\nAlpha one two", tokenizer)
    others = [build_full_prompt(static_prefix + "\tBravo nine six", tokenizer)]
    if confirm_with is not None:
        others.append(list(confirm_with))
    lim = min([len(p1)] + [len(s) for s in others])
    n = 0
    while n < lim and all(p1[n] == s[n] for s in others):
        n += 1
    return p1[:n]
