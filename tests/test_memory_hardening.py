"""Agent-process memory hardening: the bounded effects log.

The July 2026 memory audit found the agent process's one true leak:
LocalEffects._log, appended per effect call, never read or cleared.
"""

from __future__ import annotations


def test_effects_log_is_bounded(tmp_path):
    from agent.effects.local import LocalEffects

    fx = LocalEffects(working_directory=str(tmp_path))
    for i in range(2500):
        fx._log_entry("m", f"call {i}", "ok", 0.0)
    log = fx.get_log()
    assert len(log) == 2000  # deque maxlen — oldest dropped, no growth
    assert "call 2499" in log[-1].args_summary
    assert "call 499" not in log[0].args_summary  # 0..499 evicted
