"""The n_ctx_seq health read must never touch the live context.

Three identical SIGSEGVs killed the hy3 server (2026-08-07/08/09), all with
top frame libllama!llama_n_ctx_seq at KERN_INVALID_ADDRESS 0xc: get_status()
probed the LIVE context via ctypes on every health query, and a query landing
mid-rebuild (refresh or latch heal free the context before recreating it)
dereferenced the freed pointer. A native segfault is uncatchable by the
try/except that wrapped it. n_ctx_seq is immutable per built context, so the
value is cached at every build (the primary's clamp after the load,
test_session_strategy_report.py; a private vision context's own window too,
until those went on 2026-12-21) and the health path reads the int.
"""

from types import SimpleNamespace

from inference.backends.llama_cpp_backend import LlamaCppBackend
from conftest import make_config


class _FreedContext:
    """A context torn down mid-rebuild: any read of it is the crash."""

    def __getattr__(self, name):
        raise AssertionError(f"the health read touched the live context ({name})")


def test_health_reads_the_cached_window_never_the_live_context():
    b = LlamaCppBackend(make_config())
    b._primary_instance = SimpleNamespace(
        _n_ctx_seq=32768, _ctx=_FreedContext(), context_params=None
    )
    assert b.get_health_status()["n_ctx_seq"] == 32768
