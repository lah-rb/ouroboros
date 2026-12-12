"""Hybrid-memory guards found while planning turn rollback (2026-09-22).

The M-RoPE resident exception keys on rope type, and the GDN qwens and
qwen4exp are IMROPE too — on a HYBRID memory, where can_shift=False does
mean the resident seq ops fail. The exception is for attention caches.

(The resident degenerate purge's guard — a hybrid's recurrent half refusing
a tail rm on the pool's seq-0 purge, closing the session — went with pool
mode on 2026-12-11: a batched seat's purge is the engine's purge_to,
test_hybrid_batched.py.)
"""

from __future__ import annotations

import inspect


def test_mrope_resident_exception_excludes_hybrid_memory():
    from inference.backends import llama_cpp_backend as mod

    src = inspect.getsource(mod)
    hybrid_known = src.index("self._is_hybrid = self._primary_instance._model.")
    exclusion = src.index("mrope = mrope and not self._is_hybrid")
    grant = src.index("self._resident_active = can_shift or mrope")
    assert hybrid_known < exclusion < grant
