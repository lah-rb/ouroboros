"""Reasoning heads on the batched backend: which effort-point lines a family
pins (the effort line, 2026-12-04), the head-swap decisions on a seat, and
the short-window graft that builds a pinned head from the default one.

What stayed of test_pool_scaling.py when pool mode was removed (the
fork-drop plan's stage 3, 2026-12-11): its pool scaling, JIT, stream-close
and pool head tests went with pool; the effort-line session tests had been
ported to test_effort_head_swap.py and the generation-guard ones moved to
test_generation_guard.py.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from conftest import schema_config
from core.config import ModelConfig
from inference.backends.llama_cpp_backend import LlamaCppBackend
from inference.batched_engine import CacheProfile


def make_backend(max_concurrent=1) -> LlamaCppBackend:
    """A real backend that loads no model (its config is swapped per test)."""
    config = SimpleNamespace(
        cache_strategy="batched",
        resources=SimpleNamespace(
            cpu_threads=1, max_concurrent_requests=max_concurrent
        ),
        app=SimpleNamespace(backend_timeout=0.2),
        model=SimpleNamespace(family=""),
    )
    return LlamaCppBackend(schema_config(config))


# ── adaptive head-swap beyond harmony ─────────────────────────────────
#
# Pins key on the resolved effort point's LINE (formats/effort.py) since the
# effort line (2026-12-04); the real family schemas are used, so these also
# pin what each converted / shimmed family pins in production.


def _backend_with_family(
    family,
    *,
    head_swap=True,
    resident=True,
    default_effort=50,
    thinking="per_request",
    effort_points=None,
):
    from formats.registry import clear_cache

    clear_cache()
    backend = make_backend(max_concurrent=1)
    backend.config.model = ModelConfig.model_construct(
        family=family,
        reasoning_head_swap=head_swap,
        default_effort=default_effort,
        effort_points=effort_points,
        thinking=thinking,
        thinking_available=True,
        # tekken's [MODEL_SETTINGS] line is per model; a model that writes it
        post_system_line=True if family == "tekken" else None,
    )
    # the full profile asks for the resident cache, the restricted one never
    backend.config.cache_strategy = "batched" if resident else "hybrid_batched"
    LlamaCppBackend.__init__(backend, backend.config)
    return backend


def test_head_swap_enabled_for_a_bimodal_family():
    """A family qualifies when its effort points render distinct lines into
    the cached head. BIMODAL collapse (gemma, production default 100 =
    <|think|>): the only other line is the padded off-state, so ONE extra
    head is pinned, built at its point (0)."""
    b = _backend_with_family("gemma", default_effort=100)
    assert b._reasoning_head_swap is True
    assert b._reasoning_default_line == "<|think|>"
    assert b._reasoning_pins == {"  ": 0}
    # gemma's points disagree on think: a gated family. Until 2026-12-04 its
    # session head machinery stood down; now only its non-thinking head is
    # kept out of sessions (option (b)). The padded off line is quiet.
    assert b._reasoning_gated is True
    assert b._reasoning_quiet_lines == {"  "}


def test_head_swap_tekken_pins_only_high():
    """Tekken activation (2026-08-03): mistral-medium's dial is head-borne
    ([MODEL_SETTINGS] reasoning_effort), so per-request efforts need the
    head swap. Parity is natural — both rendered heads tokenize to 12
    tokens ("none" and "high" are single tokens in the tekken vocab), no
    padding trick required. With default_effort 10 (the old thinking_mode
    low; text 'none'), the 0 and 50 points collapse onto the default and only
    the 'high' head is pinned (tekken's points: 0 / 50 "none", 100 "high";
    all think, so tekken is no gate family and its head-swap stays live)."""
    b = _backend_with_family("tekken", default_effort=10)
    assert b._reasoning_head_swap is True
    assert b._reasoning_pins == {"high": 100}
    assert b._reasoning_gated is False
    assert b._reasoning_quiet_lines == set()


def test_head_swap_harmony_pins_the_two_other_words():
    b = _backend_with_family("harmony", default_effort=50)
    assert b._reasoning_head_swap is True
    assert b._reasoning_default_line == "medium"
    assert b._reasoning_pins == {"low": 10, "high": 100}


def test_head_swap_disabled_for_a_family_whose_head_has_no_slot():
    """glm4 renders no reasoning line into its head (no prefix, no
    post_system, no {reasoning} in the template): every point builds the
    same head, so pinning would be waste. Until 2026-12-04 the test was
    "harmony, or a reasoning.levels map" — mimo2's map pinned three
    identical heads."""
    for fam in ("glm4", "mimo2"):
        b = _backend_with_family(fam)
        assert b._reasoning_head_swap is False, fam


def test_head_swap_disabled_without_the_flag():
    """Off without model.reasoning_head_swap, on either profile. Until
    2026-12-15 the restricted profile (no resident cache) forced it off; it
    now honours the flag (the stale-body splice), and the load refuses it on
    a cache the splice was not measured on once the model says what it is
    (test_hybrid_head_swap.py)."""
    for resident in (True, False):
        b = _backend_with_family("harmony", head_swap=False, resident=resident)
        assert b._reasoning_head_swap is False
    assert _backend_with_family("harmony", resident=False)._reasoning_head_swap


def test_head_swap_policy_on_pins_nothing():
    """thinking: "on" serves ONE point for every request — one line, no head
    to swap to (the old code pinned every level's head regardless). Since
    D4 (2026-12-04) that point is the config's default_effort; with none
    set, the family's top, as before."""
    b = _backend_with_family("harmony", thinking="on", default_effort=None)
    assert b._reasoning_default_line == "high"
    assert b._reasoning_pins == {}
    assert b._reasoning_head_swap is False
    b = _backend_with_family("harmony", thinking="on", default_effort=50)
    assert b._reasoning_default_line == "medium"
    assert b._reasoning_pins == {}
    assert b._reasoning_head_swap is False


def test_head_swap_config_override_moves_the_pins():
    """model.effort_points replaces the family's points: a model whose card
    places its settings differently gets ITS heads pinned."""
    b = _backend_with_family(
        "harmony",
        default_effort=0,
        effort_points=[
            {"at": 0, "think": True, "line": "low"},
            {"at": 90, "think": True, "line": "high"},
        ],
    )
    assert b._reasoning_default_line == "low"
    assert b._reasoning_pins == {"high": 90}


def test_head_resolution_serves_the_family_ceiling():
    """Replaces _clamp_reasoning_level (2026-08-16, operator: a ceiling
    request on a family whose map stops lower serves the highest that
    exists, never the default): 100 resolves to harmony's "high" point and
    muse-glimmer's "xhigh"; every point's line is the default's or pinned."""
    b = _backend_with_family("harmony", default_effort=10)
    assert b._resolve_head(100).line == "high"
    assert b._resolve_head(75).line == "high"  # tie 50/100 -> the higher
    assert b._resolve_head("xhigh").line == "high"  # legacy alias
    m = _backend_with_family("muse-glimmer", default_effort=10)
    assert m._resolve_head(100).line == "xhigh"
    assert m._resolve_head(75).line.strip() == "high"
    for fam_backend in (b, m):
        lines = set(fam_backend._reasoning_pins) | {fam_backend._reasoning_default_line}
        for effort in range(0, 101):
            assert fam_backend._resolve_head(effort).line in lines


# ── Level clamp → nearest point (effort line, 2026-12-04) ──────────────
#
# A cue step pinned xhigh must serve HIGH on a family whose map stops at
# high (gpt-oss/harmony trio) — not silently fall through to the default,
# which is what an unpinned level did before 2026-08-16. That was
# _clamp_reasoning_level, a ladder walk the three head entry points shared;
# formats/effort.resolve_effort's nearest-point rule now does it for every
# site (test_head_resolution_serves_the_family_ceiling above pins the
# backend side; moved here from test_reasoning_strip.py, 2026-12-11). An unknown value is refused, not passed
# through: "not ours to interpret" became "never rendered".


def test_ceiling_request_serves_the_family_top_point():
    from formats.effort import resolve_effort
    from formats.registry import load_schema

    harmony = load_schema("harmony")
    assert resolve_effort(harmony, 100, model_cfg=None).line == "high"
    muse = load_schema("muse-glimmer")
    assert resolve_effort(muse, 100, model_cfg=None).line == "xhigh"
    with pytest.raises(ValueError):
        resolve_effort(harmony, "weird", model_cfg=None)


class _FakeHeadEngine:
    """The batched engine's head surface: pinned heads + the two control
    ops, recorded, on the full profile. splice_head_sync refuses unequal
    lengths like the real one (head vs the seat's static_len)."""

    profile = CacheProfile()

    def __init__(self, backend, persona_len=4, reasoning_len=4):
        self._persona_heads = {
            "default": SimpleNamespace(
                seq=1, n_tokens=persona_len, tokens=[1] * 4, pinned=True
            )
        }
        self._reasoning_heads = {
            line: SimpleNamespace(
                seq=100 + i, n_tokens=reasoning_len, tokens=[9] * 4, pinned=True
            )
            for i, line in enumerate(backend._reasoning_pins)
        }
        self.ops = []

    def install_head_sync(self, slot, head):
        self.ops.append(("install", head.seq))
        slot.static_len = head.n_tokens
        slot._reasoning_current = None

    def splice_head_sync(self, slot, head):
        if head.n_tokens != slot.static_len:
            self.ops.append(("refused", head.seq))
            return False
        self.ops.append(("splice", head.seq))
        return True


def _batched_backend(family, default_effort, **engine_kw):
    b = _backend_with_family(family, default_effort=default_effort)
    b._engine = _FakeHeadEngine(b, **engine_kw)
    seat = SimpleNamespace(seq=7, persona="default", static_len=4, n_tokens=4)
    return b, seat


def test_batched_gated_session_never_installs_a_non_thinking_head():
    b, seat = _batched_backend("gemma", 100)
    assert b._install_reasoning_head(seat, 0) is False
    seat.n_tokens = 10
    assert b._splice_reasoning_head(seat, 0) is False
    assert b._engine.ops == []  # no control op reached the decode thread
    # hy3: no_think is kept out, high splices in, None follows the default
    b, seat = _batched_backend("hunyuan3", 50)
    seat.n_tokens = 10
    assert b._splice_reasoning_head(seat, 0) is False
    assert b._splice_reasoning_head(seat, 100) is True
    assert seat._reasoning_current == "high"
    assert b._splice_reasoning_head(seat, None) is True
    # the default point's head is the persona's: recorded as None (the
    # engine's convention, 2026-12-15), read back as its line
    assert seat._reasoning_current is None
    assert b._current_reasoning_line(seat) == "low"
    assert b._engine.ops == [("splice", 101), ("splice", 1)]


def test_batched_refused_splice_onto_a_quiet_head_warns(caplog):
    import logging

    b, seat = _batched_backend("gemma", 0, reasoning_len=5)
    seat.n_tokens = 10
    with caplog.at_level(logging.WARNING):
        assert b._splice_reasoning_head(seat, 100) is False
    assert any("THINKING LOST" in r.getMessage() for r in caplog.records)
    assert b._engine.ops == [("refused", 100)]


# ── short-window graft pins (2026-12-04, inference/head_graft.py) ──────
#
# A non-default head is assembled from the default head where the boot's
# conditions hold: the prefix copied, the changed tokens plus the window
# evaluated, the rest copied. Otherwise the full build, as before. The fake
# heads are 40 tokens with the level at position 5 (medium 1005, low 510,
# high 600); harmony at default 50 pins low (effort 10) and high (100).


_GL = 40


_G_STATIC = [1000 + i for i in range(_GL)]


def _g_head(pos, tok, length=_GL):
    head = [1000 + i for i in range(length)]
    head[pos] = tok
    return head


def _graft_instance(static=tuple(_G_STATIC)):
    """A primary double holding ``static`` on seq 1, whose eval writes the
    ledger as the real one does, and whose ctx records the ledger at every
    whole-seq copy OFF seq 0 (what a band pin captures)."""
    from tests.conftest import RecordingCtx, make_instance

    inst = make_instance(n_tokens=len(static), n_ctx=128)
    inst.input_ids[: len(static)] = list(static)
    inst._persona = "default"
    inst.at_pin = {}

    class _Ctx(RecordingCtx):
        def memory_seq_cp(self, src, dst, p0, p1):
            super().memory_seq_cp(src, dst, p0, p1)
            if src == 0 and (p0, p1) == (-1, -1):
                inst.at_pin[dst] = (
                    inst.n_tokens,
                    [int(t) for t in inst.input_ids[: inst.n_tokens]],
                )

    inst._ctx = _Ctx()

    def _eval(toks):
        toks = list(toks)
        inst.eval_calls.append(toks)
        inst.input_ids[inst.n_tokens : inst.n_tokens + len(toks)] = toks
        inst.n_tokens += len(toks)

    inst.eval = _eval
    return inst


def _graft_backend(
    monkeypatch,
    heads,
    *,
    family="harmony",
    default_effort=50,
    graft=True,
    window=16,
    hybrid=False,
):
    b = _backend_with_family(family, default_effort=default_effort)
    b.config.model.reasoning_head_graft = graft
    b.config.model.reasoning_head_graft_window = window
    b._is_hybrid = hybrid
    monkeypatch.setattr(
        "preprocessing.builder.build_static_tokens",
        lambda config, effort=None, persona="default": list(heads[effort]),
    )
    return b


def _g_graft_ops(src, seq, p0=5, q=22, n=_GL):
    ops = [("rm", 0, 0, -1), ("cp", src, 0, 0, p0)]
    if q < n:
        ops.append(("cp", src, 0, q, n))
    return ops + [("rm", seq, 0, -1), ("cp", 0, seq, -1, -1)]


def _g_full_ops(seq):
    return [("rm", 0, 0, -1), ("rm", seq, 0, -1), ("cp", 0, seq, -1, -1)]


def _pin_lines(caplog):
    return [
        r.getMessage() for r in caplog.records if "reasoning heads by" in r.getMessage()
    ]


def _graft_batched(monkeypatch, heads, **kw):
    from inference.batched_engine import plan_seq_map

    b = _graft_backend(monkeypatch, heads, **kw)
    b.config.model.mmproj_path = None  # no projector: no vision head
    # 4 seats; default persona head on seq 4; low on 5, high on 6
    b._batched_map = plan_seq_map(4, [], list(b._reasoning_pins))
    monkeypatch.setattr(
        "preprocessing.static_tokens.get_static_tokens",
        lambda persona, config=None, raw=False: list(_G_STATIC),
    )
    primary = _graft_instance(static=())
    b._primary_instance = primary
    return b, primary


_G_PERSONA_OPS = [("rm", 0, 0, -1), ("rm", 4, 0, -1), ("cp", 0, 4, -1, -1)]


def test_batched_pins_reasoning_heads_by_graft(monkeypatch, caplog):
    import logging

    low, high = _g_head(5, 510), _g_head(5, 600)
    b, primary = _graft_batched(monkeypatch, {10: low, 100: high})
    with caplog.at_level(logging.INFO):
        heads, reasoning = b._pin_batched_heads()
    assert primary._ctx.ops == (
        _G_PERSONA_OPS
        + _g_graft_ops(4, 5)  # grafted from the default persona head's seq
        + _g_graft_ops(4, 6)
        + [("rm", 0, 0, -1)]
    )
    assert primary.eval_calls == [_G_STATIC, low[5:22], high[5:22]]
    assert primary.at_pin == {4: (_GL, _G_STATIC), 5: (_GL, low), 6: (_GL, high)}
    assert {k: (h.seq, h.tokens) for k, h in reasoning.items()} == {
        "low": (5, low),
        "high": (6, high),
    }
    assert heads["default"].seq == 4
    (line,) = _pin_lines(caplog)
    assert line.startswith(
        "🧠 pinned 2 reasoning heads by graft (window 16): effort@10 17/40 tok "
        "recomputed, effort@100 17/40 tok recomputed | 46 head cells shared with "
        "the default head | batched band | "
    ), line


@pytest.mark.parametrize(
    "kw,lengths,why",
    [
        ({"hybrid": True}, (_GL, _GL), "hybrid/recurrent model"),
        ({"graft": False}, (_GL, _GL), "model.reasoning_head_graft is false"),
        ({}, (_GL + 1, _GL + 2), "head length 41 != default 40"),
    ],
)
def test_batched_graft_falls_back_to_the_full_build(
    monkeypatch, caplog, kw, lengths, why
):
    import logging

    low, high = _g_head(5, 510, lengths[0]), _g_head(5, 600, lengths[1])
    b, primary = _graft_batched(monkeypatch, {10: low, 100: high}, **kw)
    with caplog.at_level(logging.INFO):
        _heads, reasoning = b._pin_batched_heads()
    assert primary._ctx.ops == (
        _G_PERSONA_OPS + _g_full_ops(5) + _g_full_ops(6) + [("rm", 0, 0, -1)]
    )
    assert primary.eval_calls == [_G_STATIC, low, high]
    assert primary.at_pin[5] == (len(low), low)
    assert reasoning["high"].tokens == high
    (line,) = _pin_lines(caplog)
    assert f"full ({why}" in line, line
    assert "graft (" not in line
