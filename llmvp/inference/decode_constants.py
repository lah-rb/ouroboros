"""Shared per-token decode-loop thresholds.

One source of truth for the numbers both token loops use (the batched
engine and the private vision loop, llama_cpp_backend.generate_stream_sync,
through inference/token_pipeline.TokenPipeline).
"""

# Requests at or below this many max_tokens buffer their whole output instead
# of streaming per token (menu/short-answer turns — cheaper bridging).
BUFFER_MODE_MAX_TOKENS = 16

# Extra bytes beyond the longest stop-text kept when scanning the rolling
# tail for stop sequences (multi-byte boundary slack).
STOP_TAIL_SLACK = 8

# Detokenization context: how many prior tokens are passed to detokenize()
# so llama.cpp emits correct piece boundaries. Bounded — an unbounded prior
# list re-grows the O(n²) per-token cost incremental detok exists to remove.
DETOK_TAIL = 16

# End reason for a generation stopped by its own token budget — the ENGINE's
# budget, which can sit below the caller's max_tokens (the vision loop caps at
# the context remaining; batched admission sizes against free cells), so the
# caller's `tokens_generated >= max_tokens` test cannot see the cut. Both
# loops report it; `core.inference.is_truncated` (every response's truncated
# flag) reads it.
END_LENGTH = "length"
