"""Binding-version shims for llama-cpp-python (the JamePeng fork).

soft_reset -- ``Llama.reset()`` CHANGED MEANING in fork 0.4.0 (upstream
e40b507, 2026-09-17 "align generation and embedding state cleanup"): 0.3.46
only zeroed the Python token cursor, 0.4.x also ``memory_clear(True)``s the
native context -- EVERY sequence, so every pinned persona/reasoning head,
band and (through its KV mirror) the DFlash drafter's cache. LLMVP owns its
sequences explicitly (seq_rm / seq_cp on named bands) and every one of its
reset() calls was written against the 0.3.46 meaning; on 0.4.2 the head
pinning loop wiped the drafter and DFlash drafted nothing (2026-10-10). A
call site that wants native memory cleared says so with an explicit
``memory_clear`` -- as the vision pool's release already does.
"""

from __future__ import annotations

from typing import Any

#: Python-side generation cursors that 0.4.x's reset() also clears; harmless
#: to reset on 0.3.46, where most of them do not exist.
_CURSORS = (
    ("_last_eval_output_start", 0),
    ("_last_eval_output_count", 0),
    ("_restored_logits", None),
    ("_prefilled_prompt", None),
    ("_state_needs_speculative_reset", False),
)


def soft_reset(llama: Any) -> None:
    """Reset a Llama's Python-side token state ONLY -- never its native KV
    (the 0.3.46 ``Llama.reset()`` meaning, on every binding version)."""
    llama.n_tokens = 0
    for attr, value in _CURSORS:
        if hasattr(llama, attr):
            setattr(llama, attr, value)
