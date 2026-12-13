"""The per-stream guard must know the TRUE per-seq window.

WHY. Under ``kv_unified: false`` llama.cpp splits the allocation across
sequences (``n_ctx_seq ≈ n_ctx / n_seq_max``), but every LLMVP guard keyed off
``inst._n_ctx = min(n_ctx, model_max_context)`` — blind to the divisor. The
stock resident band is 12 seqs, and every historical casualty is exactly /12:
OLMo 65,536 → 5,632 (first design prompt failed to decode), qwen3.5 264,192 →
22,016 (silent amputation), and the 2026-07-29 sweep's hy3 row, whose 2,730-cell
window fell below its own 1,793-token static prefix and died with
``Llama.eval(decode): Failed completely even with batch size 1``.

The context's ``n_ctx_seq`` is correct in BOTH modes (it returns n_ctx under
kv_unified). These tests pin the clamp sites that read it.
"""

from __future__ import annotations


class TestClampSites:
    """The helper is only useful if every _n_ctx establishment site uses it.
    Source-order guards, because the sites need a real model to
    integration-test and a silent revert at any one re-opens the blind spot.
    (The pool's slot and refresh sites went with pool mode on 2026-12-11.)"""

    def _src(self):
        import inspect

        from inference.backends import llama_cpp_backend as mod

        return inspect.getsource(mod)

    def test_primary_is_clamped_too(self):
        """Upstream Llama set the primary's _n_ctx to the TOTAL allocation —
        before this, a session on a fragmented context had no guard at all."""
        src = self._src()
        assert (
            "_p._n_ctx = min(c for c in (int(_p._n_ctx), _lim, _seq_lim) if c)" in src
        )

    def test_health_reports_the_real_window(self):
        src = self._src()
        assert 'info["n_ctx_seq"]' in src

    def test_strategy_line_prefers_the_measured_window(self):
        src = self._src()
        assert "seq_win or (n_ctx // n_seq)" in src
