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

apply_kv_rows -- llama.cpp reads LLAMA_KV_ROWS_DISABLE when a context is
made and has no parameter for it, so ``model.kv_rows`` reaches it through
the environment, before the first context of the process.
"""

from __future__ import annotations

import os
from typing import Any, MutableMapping, Optional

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


#: llama.cpp (llama-context.cpp): set, at any value, it drops the per-sequence
#: attention slices of a unified cache for one dense-mask attention.
KV_ROWS_DISABLE = "LLAMA_KV_ROWS_DISABLE"


def apply_kv_rows(
    setting: Optional[bool], environ: Optional[MutableMapping[str, str]] = None
) -> Optional[bool]:
    """Carry ``model.kv_rows`` into the environment llama.cpp reads when it
    makes a context. Call it BEFORE the first context of the process: every
    context made after it (the drafter's too) reads the same switch.

    None leaves the environment as the operator set it. Returns what the next
    context will get: True = per-sequence slices (llama.cpp's default),
    False = one dense-mask attention."""
    env = os.environ if environ is None else environ
    if setting is False:
        env[KV_ROWS_DISABLE] = "1"
    elif setting is True:
        env.pop(KV_ROWS_DISABLE, None)
    return KV_ROWS_DISABLE not in env
