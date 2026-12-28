#!/usr/bin/env python3
"""
Tokenizer Utilities

This module provides helper functions for tokenization and detokenization
over the GGUF model's own vocabulary (ouro_llama).
"""

import threading
from typing import List, Optional, Any

# Local imports
from core.config import get_config

# Tokenizer cache KEYED BY MODEL PATH (thread-safe init). Keying — not a
# single slot — makes correctness across model swaps structural: a new
# active model resolves to a new key, so no reset choreography can be
# forgotten (Phase 2a of MULTI_MODEL_PLAN.md).
_tokenizer_cache: dict = {}
_tokenizer_lock = threading.Lock()


def _create_llama_tokenizer(config):
    """The vocab-only tokenizer for ``config``'s model: ouro's Model loaded vocab-only (the GGUF header and
    vocabulary, no weights, no context) on the process's bundle."""
    from inference.llama_compat import ouro_module
    from inference.load_options import model_options

    overrides = config.model.kv_overrides
    return ouro_module().Model(
        str(config.model.path),
        model_options({"n_gpu_layers": -1}, vocab_only=True),
        kv_overrides=dict(overrides) if overrides else None,
    )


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
        The backend-delegating wrapper (active model) or a vocab-only ouro
        Model; both answer ouro Model's tokenize / detokenize / n_vocab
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

        # The serving backend tokenizes for the active model.
        if backend is not None:
            tokenizer = _BackendTokenizerWrapper()
        else:
            tokenizer = _create_llama_tokenizer(cfg)

        _tokenizer_cache[key] = tokenizer
        return tokenizer


class _BackendTokenizerWrapper:
    """
    The active model's tokenizer: the serving backend's, with ouro Model's
    tokenize / detokenize / n_vocab / token_is_eog.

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
            from core.errors import RetryShortly

            raise RetryShortly("no backend resident (mid-swap?) — retry shortly")
        return backend

    def tokenize(
        self, text: bytes, add_special: bool = False, parse_special: bool = False
    ) -> List[int]:
        """Tokenize text (bytes, as ouro's Model takes it). The backend never
        adds BOS here: ``add_special`` is not applied."""
        text_str = text.decode("utf-8") if isinstance(text, bytes) else text
        return self.backend.tokenize(text_str, special=parse_special)

    def detokenize(self, ids: List[int]) -> bytes:
        """Detokenize IDs (bytes, as ouro's Model returns them)."""
        text = self.backend.detokenize(ids)
        return text.encode("utf-8") if isinstance(text, str) else text

    def token_is_eog(self, token: int) -> bool:
        """Whether the primary model's vocabulary ends a generation on it."""
        return bool(self.backend._primary_instance._model.token_is_eog(int(token)))

    @property
    def n_vocab(self) -> int:
        """Vocab size of the backend's primary model (0 if unavailable)."""
        inst = getattr(self.backend, "_primary_instance", None)
        try:
            return int(inst._model.n_vocab) if inst is not None else 0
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
        tokenizer: Tokenizer instance (ouro's Model, the backend wrapper, or a
                   transformers tokenizer)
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
        # ouro's Model interface
        return tokenizer.tokenize(
            text.encode("utf-8"), add_special=add_bos, parse_special=special
        )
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
        # ouro's Model interface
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
