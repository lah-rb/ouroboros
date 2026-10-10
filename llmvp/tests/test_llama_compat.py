"""Fork 0.4.0 changed Llama.reset(): it now memory_clear(True)s the whole
native context. LLMVP's resets were all written against 0.3.46's meaning
(zero the Python cursor) -- on 0.4.2 the head-pinning loop wiped every band
and, through its KV mirror, the DFlash drafter (2026-10-10)."""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

from inference.llama_compat import soft_reset

ROOT = Path(__file__).resolve().parent.parent


class _Ctx:
    def __init__(self):
        self.cleared = 0

    def memory_clear(self, data):
        self.cleared += 1


def test_soft_reset_zeroes_the_python_state_and_never_clears_native_memory():
    ctx = _Ctx()
    llama = SimpleNamespace(
        _ctx=ctx,
        n_tokens=1855,
        _last_eval_output_start=3,
        _last_eval_output_count=4,
        _restored_logits=[1.0],
        _prefilled_prompt="p",
    )
    # what 0.4.x's own reset() would do
    llama.reset = lambda: (ctx.memory_clear(True), setattr(llama, "n_tokens", 0))
    soft_reset(llama)
    assert ctx.cleared == 0, "soft_reset must never touch native KV"
    assert llama.n_tokens == 0 and llama._restored_logits is None
    assert llama._last_eval_output_start == 0 and llama._prefilled_prompt is None
    # a 0.3.46 Llama without the newer cursors is fine too
    old = SimpleNamespace(n_tokens=9)
    soft_reset(old)
    assert old.n_tokens == 0 and not hasattr(old, "_restored_logits")


def test_no_llama_reset_call_remains_in_the_server():
    """Every Llama reset goes through soft_reset (or an explicit memory_clear
    where a wipe is meant); a raw .reset() on an instance would silently
    change meaning with the binding version."""
    pat = re.compile(
        r"\b(instance|inst|llm_inst|primary|llm|llama|_llama|_primary_instance)\.reset\(\)"
    )
    hits = []
    for sub in ("inference", "core", "api", "preprocessing"):
        for f in (ROOT / sub).rglob("*.py"):
            for i, line in enumerate(f.read_text().splitlines(), 1):
                if pat.search(line) and not line.lstrip().startswith("#"):
                    hits.append(f"{f.relative_to(ROOT)}:{i}: {line.strip()}")
    assert not hits, "raw Llama.reset() calls:\n" + "\n".join(hits)
