"""Think-hold: close-tag ban for the first N generated tokens.

The laguna advisory-opener finding (2026-08-02): the model closes a
prefilled <think> at p=0.96 under the agent persona but thinks at p=0.994
under vanilla chat — and ONE deflected close attempt drops it into a full,
correct reasoning block. These tests pin the sampler mechanics, the
renderer gate (engages exactly when the genprompt prefills the opener),
and the payload resolution (single-token close tags only).
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent.parent))

from inference.think_hold import (
    ThinkHoldSampler,
    resolve_think_hold_kwargs,
)  # noqa: E402
from conftest import schema_config  # noqa: E402


class _Cand:
    def __init__(self, tid: int, logit: float):
        self.id = tid
        self.logit = logit


class _Array:
    def __init__(self, cands):
        self.data = cands
        self.size = len(cands)


def test_sampler_bans_token_inside_window_only():
    s = ThinkHoldSampler(ban_token_id=19, hold_tokens=3)
    for step in range(5):
        arr = _Array([_Cand(19, 10.0), _Cand(7, 1.0)])
        s._apply(arr)
        if step < 3:
            assert arr.data[0].logit <= -1e29, f"step {step}: ban must apply"
        else:
            assert arr.data[0].logit == 10.0, f"step {step}: window over"
        assert arr.data[1].logit == 1.0  # other tokens untouched
        s._accept(7)


def test_sampler_reset_rearms_the_window():
    s = ThinkHoldSampler(ban_token_id=19, hold_tokens=1)
    s._accept(7)
    arr = _Array([_Cand(19, 5.0)])
    s._apply(arr)
    assert arr.data[0].logit == 5.0  # window already spent
    s._reset()
    arr2 = _Array([_Cand(19, 5.0)])
    s._apply(arr2)
    assert arr2.data[0].logit <= -1e29  # re-armed


def test_sampler_no_ban_token_in_candidates_is_harmless():
    s = ThinkHoldSampler(ban_token_id=19, hold_tokens=2)
    arr = _Array([_Cand(1, 1.0), _Cand(2, 2.0)])
    s._apply(arr)
    assert [c.logit for c in arr.data] == [1.0, 2.0]


# ── renderer gate: laguna engages exactly when the opener is prefilled ─


def _laguna_renderer(thinking_policy: str):
    from formats.registry import clear_cache, get_renderer

    cfg = schema_config(
        model=SimpleNamespace(
            thinking=thinking_policy, thinking_available=True, family="laguna"
        )
    )
    import core.config as ccfg

    patcher = patch.object(ccfg, "get_config", lambda: cfg)
    patcher.start()
    clear_cache()
    return get_renderer("laguna"), patcher


def test_laguna_think_hold_engages_on_enabled_levels_only():
    r, p = _laguna_renderer("per_request")
    try:
        # the 100 point (the old medium / high: 50, 75 resolve to it)
        assert r.think_hold(100) == ("</think>", 10)
        assert r.think_hold(75) == ("</think>", 10)
        assert r.think_hold(50) == ("</think>", 10)
        # None -> 0 (no default_effort); the 0 point (the old low; 10
        # resolves to it) is the official disabled form (close-only)
        assert r.think_hold(None) is None
        assert r.think_hold(0) is None
        assert r.think_hold(10) is None
    finally:
        p.stop()


def test_laguna_think_hold_off_policy_never_engages():
    r, p = _laguna_renderer("off")
    try:
        for effort in (None, 0, 10, 50, 75, 100):
            assert r.think_hold(effort) is None
    finally:
        p.stop()


def test_gemma_never_holds_no_opener_prefill():
    """Gemma's enabled branch emits NO opener (the model opens its own
    channel) — the hold must never engage even if someone sets the field."""
    from formats.registry import clear_cache, get_renderer

    cfg = schema_config(
        model=SimpleNamespace(
            thinking="per_request", thinking_available=True, family="gemma"
        )
    )
    import core.config as ccfg

    with patch.object(ccfg, "get_config", lambda: cfg):
        clear_cache()
        r = get_renderer("gemma")
        for effort in (None, 0, 10, 50, 75, 100):
            assert r.think_hold(effort) is None


# ── payload resolution ────────────────────────────────────────────────


class _FakeTok:
    def __init__(self, ids):
        self._ids = ids

    def tokenize(self, text, add_special=False, parse_special=False):
        return list(self._ids)


def test_resolve_payload_single_token_close():
    r, p = _laguna_renderer("per_request")
    try:
        got = resolve_think_hold_kwargs(r, _FakeTok([19]), "high")
        assert got == {"token_id": 19, "n": 10}
        assert resolve_think_hold_kwargs(r, _FakeTok([19]), "low") is None
    finally:
        p.stop()


def test_resolve_payload_refuses_multitoken_close():
    r, p = _laguna_renderer("per_request")
    try:
        assert resolve_think_hold_kwargs(r, _FakeTok([532, 1437]), "high") is None
    finally:
        p.stop()


def test_the_built_params_ban_the_close_tag_for_the_window():
    """The armed sampler bans the payload's token for its window, at the
    CUSTOM slot ahead of the truncators (test_think_shut pins the untouched
    chain without a payload)."""
    from inference.batched_engine import build_sampling_params
    from ouro_llama.sampling import CommonSamplerType as T

    params = build_sampling_params(
        {"think_hold": {"token_id": 19, "n": 2}}, seed=1, fallback_seed=1
    )
    (custom,) = params.custom_samplers
    for step in range(3):
        arr = _Array([_Cand(19, 10.0), _Cand(7, 1.0)])
        custom.apply_func(arr)
        assert (arr.data[0].logit <= -1e29) is (step < 2), step
        assert arr.data[1].logit == 1.0
        custom.accept_func(7)
    assert params.samplers[:4] == [T.PENALTIES, T.DRY, T.TOP_N_SIGMA, T.CUSTOM]
