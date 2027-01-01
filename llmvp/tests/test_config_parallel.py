"""The configs that serve several requests at once: what their pools admit together, by the engine's own count (2026-12-31).

"Swarm", the operator, 2026-12-31: "I just mean a model serving multiple questions in parallel. Nothing more." A batched
server's seats share one pool of cells, and a stream reserves its head, its prompt and its whole budget when it is
admitted. So a config serves N at once only where N of those fit; the stream that does not fit is given what is left
(cut short, perhaps) or waits.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

import core.config as C
from conftest import make_request, pool_engine, pool_seat
from inference.batched_engine import (
    CacheProfile,
    PersonaHead,
    StreamPhase,
    _AdmitVerdict,
)

#: The head every seat forks: SOUL.md under Qwen 3.8's top sentence (test_hybrid_head_swap.py counts the sentences).
QWEN_HEAD = 1_972
#: What a call's context held when it began, in the rig's stored Qwen arm (tier_20261220-225153, 17,627 calls): the half
#: of them were below this.
MEDIAN_CONTEXT = 20_313


def _config(name):
    raw, _b, _o = C._resolve_raw_config(
        C.resolve_config_path(name), logging.getLogger("t")
    )
    return C._build_config(raw)


def _engine(cfg, level_heads=0):
    """The engine's admission count over the config's pool."""
    eng = pool_engine()
    eng._llama = SimpleNamespace(
        _n_ctx=cfg.model.n_ctx, _n_ctx_pool=cfg.model.n_ctx, _ctx=eng._llama._ctx
    )
    eng._n_batch = cfg.model.n_batch
    eng.profile = CacheProfile(restricted=cfg.restricted_profile, recurrent=True)
    eng._seats = []
    eng._reasoning_heads = {
        str(i): PersonaHead(f"level{i}", 90 + i, [1] * QWEN_HEAD, line=str(i))
        for i in range(level_heads)
    }
    return eng


def _admitted(cfg, asks, level_heads=0) -> list:
    """Each of ``asks`` (context, budget) in turn: the budget it is admitted with, None where it has to wait."""
    eng = _engine(cfg, level_heads)
    window = cfg.model.stream_context_limit
    got = []
    for i, (context, budget) in enumerate(asks):
        seat = pool_seat(i, n_ctx=window, n_tokens=QWEN_HEAD)
        seat.static_len = QWEN_HEAD
        eng._seats.append(seat)
        prompt = [1] * (context - QWEN_HEAD)
        req = make_request(f"r{i}", prompt, max_tokens=budget, slot=seat)
        best, verdict = eng._size_against_pool(req, window, context)
        if verdict is not _AdmitVerdict.ADMIT:
            got.append(None)
            continue
        got.append(best)
        eng._streams[f"r{i}"] = SimpleNamespace(
            phase=StreamPhase.DECODING,
            req=req,
            slot=seat,
            gen_start_pos=context,
            effective_max=best,
        )
    return got


PARALLEL = "qwen3.8-27b-cuda-parallel"


def test_the_rigs_parallel_qwen_admits_a_call_a_seat_at_its_full_limit():
    cfg = _config(PARALLEL)
    limit, seats = cfg.generation.max_tokens_default, C.resolve_working_seats(
        cfg.resources
    )
    assert seats == 4 and limit == 40_960
    asks = [(MEDIAN_CONTEXT, limit)] * seats
    assert _admitted(cfg, asks) == [limit] * seats
    # the most context four calls may begin with, each, and keep the whole limit
    assert _admitted(cfg, [(23_552, limit)] * seats) == [limit] * seats
    assert _admitted(cfg, [(23_553, limit)] * seats)[-1] < limit


def test_without_a_limit_the_first_call_holds_the_whole_pool():
    """The tensor config, and the reason the parallel one states a limit."""
    cfg = _config("qwen3.8-27b-cuda-tensor")
    window = cfg.model.stream_context_limit
    first, second = _admitted(cfg, [(MEDIAN_CONTEXT, window)] * 2)
    assert first > 200_000 and second is None


def test_the_parallel_config_is_the_tensor_one_but_for_its_seats_limit_and_scheme():
    cfg, base = _config(PARALLEL), _config("qwen3.8-27b-cuda-tensor")
    ours, theirs = cfg.model_dump(), base.model_dump()
    differ = {
        (section, key)
        for section in (
            "app",
            "model",
            "prompt",
            "generation",
            "knowledge",
            "resources",
        )
        for key in ours[section]
        if ours[section][key] != theirs[section][key]
    }
    assert differ == {
        ("model", "name"),
        ("model", "speculative_scheme"),
        ("generation", "max_tokens_default"),
        ("generation", "below_window"),
        ("resources", "max_concurrent_requests"),
    }
    assert "never" in cfg.generation.below_window.costs  # an arm for the ladder
    # A block for each number of streams its seats can have writing (measured 2027-01-01).
    assert len(cfg.model.speculative_scheme) == cfg.resources.max_concurrent_requests
    assert max(cfg.model.speculative_scheme) <= cfg.model.speculative_n_max


def test_the_macs_gpt_oss_pool_holds_four_whole_windows():
    """No limit, and four missions' calls side by side; a fifth is admitted with the rest of the pool."""
    cfg = _config("gpt-oss-120b-a5-swarm-524k")
    window = cfg.model.stream_context_limit
    got = _admitted(cfg, [(MEDIAN_CONTEXT, window)] * 5)
    assert got[:4] == [window - MEDIAN_CONTEXT] * 4
    assert got[4] == 589_824 - 2 * 2048 - 4 * window - MEDIAN_CONTEXT


@pytest.mark.parametrize(
    "name",
    [
        "gpt-oss-120b-a5-swarm-524k",
        "gpt-oss-120b-a5-corpus-131k",
        "gpt-oss-120b-a5-swarm",
        "muse-glimmer-30b-swarm",
        "qwen3.8-27b-batched",
    ],
)
def test_a_mac_config_of_many_seats_reads_its_cache_whole(name):
    """llama.cpp's row gather (kv_rows, its default since November 2026) reserves on Metal, in the Mac's tree, one
    layer's K and V for the WHOLE POOL for EVERY sequence: gpt-oss's 2,048 bytes x 589,824 cells x 141 sequences are 159
    GiB, the buffer gpt-oss-120b-a5-swarm-524k asked for on 2026-12-31 and could not have.
    """
    assert _config(name).model.kv_rows is False
