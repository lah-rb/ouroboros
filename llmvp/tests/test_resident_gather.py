"""The memory governor's charge for the meta backend's gather (2026-12-21).

Under tensor split a DFlash2 (selector) drafter's TOP_K and GET_ROWS need
whole rows of its vocabulary logits, which the meta backend's fix
(dev/llama_bindings/meta_gather, bundle fork-b11372-gather) gathers onto one
card. That card takes a copy of the other card's slice, the joined logits and
the full-vocabulary sort's temporaries in its CUDA pool; the others the small
results they receive. All of it comes at the first draft and grows with the
rows of a draft, and a card that cannot give it aborts the process. The
governor charges it (core/resident_models.meta_gather), where it lands, only
to a config that gathers.

No GPU and no model file: the cards are a fake table, and the headers are
what gguf_sizes.head read from the rig's files on 2026-12-21.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from conftest import schema_config  # noqa: E402
from core import config as C  # noqa: E402
from core import context_probe  # noqa: E402
from core import resident_models as rm  # noqa: E402
from inference import gguf_sizes  # noqa: E402
from inference.backends import factory  # noqa: E402

MiB = 1024**2
GiB = 1024**3

TENSOR = "qwen3.8-27b/qwen3.8-27b-cuda-tensor.yaml"
LAYER = "qwen3.8-27b/qwen3.8-27b-cuda.yaml"
MUSE = "muse-glimmer-30b/muse-glimmer-30b-cuda.yaml"
MUSE_PLAIN = "experiments/muse-glimmer-30b/muse-glimmer-30b-cuda-nodflash.yaml"

QWEN = "/home/lah-rb/models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-IQ4_XS.gguf"
DFLASH2 = (
    "/home/lah-rb/models/z-lab/Qwen3.8-27B-DFlash2-GGUF/Qwen3.8-27B-DFlash2-Q8_0.gguf"
)
DFLASH1 = "/home/lah-rb/models/dflash-kquant.gguf"  # muse's drafter
#: gguf_sizes.head of the three files (scalar keys used here, head tensors)
HEADS = {
    DFLASH2: (
        {
            "general.architecture": "dflash",
            "dflash.block_count": 5,
            "dflash.block_size": 8,
            "dflash.selector_rank": 256,
            "dflash.selector_top_k": 16,
        },
        {},
    ),
    QWEN: (
        {
            "general.architecture": "qwen35",
            "qwen35.block_count": 65,
            "qwen35.nextn_predict_layers": 1,
        },
        {"output.weight": 248_320, "token_embd.weight": 248_320},
    ),
    DFLASH1: (
        {
            "general.architecture": "dflash",
            "dflash.block_count": 5,
            "dflash.block_size": 16,
        },
        {},
    ),
}

#: qwen3.8-27b-cuda-tensor's gather (MetaGather.by_device), worked by hand.
#: Its largest draft: two seats writing, block 4 (speculative_scheme [3, 4]),
#: 2 x (4 + 1) = 10 rows of 248,320 F32 logits; the draft before it 2 x 4 = 8.
LOGITS_10 = 4 * 248_320 * 10
LOGITS_8 = 4 * 248_320 * 8
#: CUDA0, the gather card (even slices: the lower index): the copy of CUDA1's
#: half and the joined logits at 10 rows, and the larger of the sort at 10 rows
#: (sorted ids, ids, keys, sorted keys, CUB's keys + values: 6 planes, plus the
#: segment offsets and CUB's 255 bytes, each padded to 128) and the sort at
#: 8 rows plus the 8-row arena that is freed only once the 10-row one exists.
SORT_10 = 6 * LOGITS_10 + 128 + 256
SORT_8 = 6 * LOGITS_8 + 128 + 256
CUDA0 = LOGITS_10 // 2 + LOGITS_10 + max(SORT_10, SORT_8 + LOGITS_8 // 2 + LOGITS_8)
#: CUDA1: the two results it receives (16 ids, 16 values a row), at 10 rows and
#: the 8-row pair it grows from.
CUDA1 = 2 * 640 + 2 * 512
CHARGE = {0: CUDA0, 1: CUDA1}


@pytest.fixture
def rig(monkeypatch):
    """The two 3090s as ggml enumerates them, the files' headers, and a load
    priced from fixed figures (the weights and KV are not under test)."""
    total = 24123 * MiB
    monkeypatch.setattr(rm, "is_unified_memory", lambda: False)
    monkeypatch.setattr(
        rm,
        "gpu_devices",
        lambda: [
            {"index": 0, "name": "CUDA0", "free_bytes": total, "total_bytes": total},
            {"index": 1, "name": "CUDA1", "free_bytes": total, "total_bytes": total},
        ],
    )
    monkeypatch.setattr(rm, "headroom_bytes", lambda d=0: 1 * GiB)
    heads = dict(HEADS)
    monkeypatch.setattr(
        gguf_sizes, "head", lambda p: tuple(dict(x) for x in heads[str(p)])
    )
    weights = {QWEN: 14 * 10**9}
    monkeypatch.setattr(
        gguf_sizes, "weights_bytes_total", lambda p, *a: weights.get(str(p), 10**9)
    )
    monkeypatch.setattr(context_probe, "kv_bytes_per_token", lambda p, m: 1000)
    monkeypatch.setattr(rm.os.path, "getsize", lambda p: 840 * MiB)
    monkeypatch.setattr(factory, "get_backend", lambda: None)
    return SimpleNamespace(heads=heads, weights=weights)


def _config(name: str):
    raw, _, _ = C._resolve_raw_config(C.CONFIGS_DIR / name, logging.getLogger("t"))
    return C._build_config(raw)


def _without_drafter(name: str):
    cfg = _config(name)
    cfg.model.speculative_type = None
    return cfg


def _minus(a: dict, b: dict) -> dict:
    return {
        d: a.get(d, 0) - b.get(d, 0)
        for d in set(a) | set(b)
        if a.get(d, 0) - b.get(d, 0)
    }


# ── the charge ───────────────────────────────────────────────────────────


def test_the_tensor_variant_is_charged_its_gather_on_the_gather_card(rig):
    """Two even slices of the borrowed head, so CUDA0 gathers; 74.5 MB there
    (59.6 of them the sort's), 2.3 KB on CUDA1. It is in what the config claims
    (the priced check) and in what it needs (the measured one), and nothing
    else of its price moves."""
    cfg = _config(TENSOR)
    plan = rm.meta_gather(cfg)
    assert (plan.n_vocab, plan.top_k, plan.slices, plan.device) == (
        248_320,
        16,
        (124_160, 124_160),
        0,
    )
    assert (plan.rows, plan.rows_below) == (10, 8)
    assert plan.arena(10) == {0: LOGITS_10 // 2 + LOGITS_10, 1: 2 * 640}
    assert plan.sort(10) == SORT_10
    assert rm.gather_by_device(cfg) == CHARGE == {0: 74_496_384, 1: 2_304}
    for price in (rm.footprint_by_device, rm.need_by_device):
        assert _minus(price(cfg), price(_without_drafter(TENSOR))) == CHARGE


@pytest.mark.parametrize(
    "name",
    [LAYER, MUSE, MUSE_PLAIN],
    ids=["layer-split", "muse-first-kind-drafter", "no-drafter"],
)
def test_a_config_that_does_not_gather_is_charged_nothing(rig, name):
    """The same DFlash2 drafter on a layer split (the head's card holds whole
    rows); muse's drafter under tensor split (no selector in its file: its
    rows are read on the host); muse without a drafter."""
    cfg = _config(name)
    assert rm.meta_gather(cfg) is None
    assert rm.gather_by_device(cfg) == {}
    for price in (rm.footprint_by_device, rm.need_by_device):
        assert price(cfg) == price(_without_drafter(name))


def test_one_card_gathers_nothing(rig, monkeypatch):
    """A tensor split on one card holds every row there: nothing to gather."""
    monkeypatch.setattr(
        rm,
        "gpu_devices",
        lambda: [{"index": 0, "name": "CUDA0", "free_bytes": 1, "total_bytes": 1}],
    )
    assert rm.meta_gather(_config(TENSOR)) is None


@pytest.mark.parametrize(
    "drafter_head, target_head, target_arch",
    [
        ({}, {"token_embd.weight": 248_320}, "qwen35"),
        ({"token_embd.weight": 248_320}, None, "qwen35"),
        ({}, None, "deepseek4"),
    ],
    ids=["target-ties-its-head", "drafter-ties-its-own", "deepseek-v4-target"],
)
def test_a_head_tensor_split_does_not_divide_gathers_nothing(
    rig, drafter_head, target_head, target_arch
):
    """Tensor split divides an output.weight by its rows; a head tied to
    token_embd, and DeepSeek-V4's, it mirrors: every card has whole rows."""
    keys, rows = rig.heads[DFLASH2]
    rig.heads[DFLASH2] = (keys, drafter_head)
    tkeys, trows = rig.heads[QWEN]
    rig.heads[QWEN] = (
        {**tkeys, "general.architecture": target_arch},
        trows if target_head is None else target_head,
    )
    assert rm.meta_gather(_config(TENSOR)) is None


def test_a_drafter_with_its_own_head_gathers_that_head(rig):
    """Its vocabulary, and its own layer count for the rounding: 5 layers on
    two cards puts the odd row on CUDA0 (the remainder goes to card
    (1 + 5 % 2) % 2), which then gathers."""
    keys, _ = rig.heads[DFLASH2]
    rig.heads[DFLASH2] = (keys, {"output.weight": 151_937})
    plan = rm.meta_gather(_config(TENSOR))
    assert (plan.n_vocab, plan.slices, plan.device) == (151_937, (75_969, 75_968), 0)


def test_an_unreadable_drafter_is_charged_nothing(rig, monkeypatch, caplog):
    """The backend serves without a drafter it cannot load (_make_drafter)."""

    def unreadable(path):
        raise OSError("gone")

    monkeypatch.setattr(gguf_sizes, "head", unreadable)
    with caplog.at_level(logging.WARNING):
        assert rm.meta_gather(_config(TENSOR)) is None
    assert "its gather not counted" in caplog.text


# ── where it lands ───────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "rows, tensor_split, n_layer, slices",
    [
        (248_320, [1, 1], 64, (124_160, 124_160)),
        (248_321, [1, 1], 64, (124_160, 124_161)),  # the odd row to the last card
        (248_321, [1, 1], 65, (124_161, 124_160)),  # rotated by the layer count
        (248_321, None, 64, (124_160, 124_161)),  # no tensor_split: equal, integers
        (248_320, [1, 3], 64, (62_080, 186_240)),
        (248_320, [40, 12], 64, (191_015, 57_305)),  # float32, rounded down
    ],
)
def test_the_head_is_split_as_llama_cpp_splits_it(rows, tensor_split, n_layer, slices):
    assert rm._head_slices(rows, tensor_split, 2, n_layer) == slices


def test_the_card_with_the_larger_slice_gathers(rig):
    """[1, 3]: CUDA1 holds three quarters, so it receives CUDA0's quarter and
    joins the rows; CUDA0 receives the results."""
    cfg = _config(TENSOR)
    cfg.model.tensor_split = [1, 3]
    plan = rm.meta_gather(cfg)
    assert (plan.slices, plan.device) == ((62_080, 186_240), 1)
    assert plan.arena(10) == {0: 2 * 640, 1: 4 * 62_080 * 10 + LOGITS_10}
    assert set(plan.by_device) == {0, 1}
    assert plan.by_device[0] == CUDA1


# ── how large a draft gets ───────────────────────────────────────────────


def test_the_largest_draft_follows_the_scheme_and_the_seats(rig):
    """Each stream drafting is its last token and a block; every block is the
    longest asked for, 1 to the scheme's block for the streams writing, and
    any of them may be drafting."""
    cfg = _config(TENSOR)
    assert rm._draft_rows(cfg, 4) == [2, 3, 4, 5, 6, 8, 10]
    cfg.model.speculative_scheme = [3, 0]  # two writing: plain
    assert rm._draft_rows(cfg, 4) == [2, 3, 4]
    cfg.model.speculative_scheme = [4, 4]
    assert rm._draft_rows(cfg, 3) == [2, 3, 4, 6, 8], "never past the drafter's n_max"
    cfg.model.speculative_scheme = [0]
    assert rm._draft_rows(cfg, 4) == []
    assert rm.meta_gather(cfg) is None, "a scheme that never drafts gathers nothing"


def test_the_drafters_block_caps_the_draft(rig):
    """The drafter's file says block 8: at most 7 drafts a block, whatever
    speculative_n_max asks for (speculative_dflash.drafter_n_max)."""
    cfg = _config(TENSOR)
    cfg.model.speculative_n_max = 12
    cfg.model.speculative_scheme = None
    assert rm.meta_gather(cfg).rows == 2 * (7 + 1)


def test_a_wide_draft_is_cut_at_the_drafters_batch_and_split_at_its_ubatch(rig):
    """32 seats of 7 drafts: 256 rows fit the drafter's batch (DRAFT_BATCH),
    and llama.cpp computes them as graphs of n_ubatch rows."""
    cfg = _config(TENSOR)
    cfg.resources.max_concurrent_requests = 40
    cfg.model.speculative_scheme = None
    cfg.model.speculative_n_max = 7
    assert rm._draft_rows(cfg, 7)[-1] == 256, "32 of the 40 streams' blocks of 8"
    cfg.model.n_ubatch = 96
    assert rm._draft_rows(cfg, 7)[-1] == 96


def test_a_block_past_the_drafters_batch_waits_for_the_next_step(rig):
    """A drafter batch of 15 rows holds seven blocks of one draft (2 rows
    each) and leaves the eighth stream out (speculative_dflash
    DFlashDrafter.draft): 14 rows, where all eight would have made 16."""
    cfg = _config(TENSOR)
    cfg.resources.max_concurrent_requests = 8
    cfg.model.speculative_scheme = [1] * 8
    cfg.model.n_batch = cfg.model.n_ubatch = 15
    assert rm._draft_rows(cfg, 4) == [2, 4, 6, 8, 10, 12, 14]


def test_one_stream_writing_peaks_at_its_largest_sort():
    """One seat drafting 3 (rows 2 to 4): the sort at 4 rows outgrows the
    3-row sort and arena it grows from."""
    plan = rm.MetaGather(
        n_vocab=248_320,
        top_k=16,
        slices=(124_160, 124_160),
        device=0,
        rows=4,
        rows_below=3,
    )
    assert plan.sort(4) > plan.sort(3) + plan.arena(3)[0]
    assert plan.by_device[0] == plan.arena(4)[0] + plan.sort(4)
    alone = rm.MetaGather(**{**vars(plan), "rows_below": 0})
    assert alone.by_device == {0: plan.arena(4)[0] + plan.sort(4), 1: 2 * 256}


def test_growing_into_the_largest_draft_can_be_the_peak():
    """16 streams x 8 rows: the arena is the review's ~191 MB, but the sort
    stops growing at 67 rows a chunk (64 MiB) while the 120-row arena is
    still held when the 128-row one is allocated."""
    plan = rm.MetaGather(
        n_vocab=248_320,
        top_k=16,
        slices=(124_160, 124_160),
        device=0,
        rows=128,
        rows_below=120,
    )
    arena_128 = 4 * 248_320 * 128 * 3 // 2
    arena_120 = 4 * 248_320 * 120 * 3 // 2
    assert plan.arena(128)[0] == arena_128 == 190_709_760
    assert plan.sort(128) == plan.sort(67) == 6 * 4 * 248_320 * 67 + 384 + 256
    assert plan.by_device == {
        0: arena_128 + plan.sort(120) + arena_120,
        1: 2 * 4 * 16 * 128 + 2 * 4 * 16 * 120,
    }


# ── a loaded model owes what has not grown yet ───────────────────────────


class _Loaded:
    """A loaded backend as the governor reads it."""

    def __init__(self, config, rows):
        self.config = config
        self.vision_paths_served: set = set()
        self.rows = rows

    def drafter_rows(self):
        return self.rows


@pytest.mark.parametrize(
    "rows, owed",
    [(0, CHARGE), (8, CHARGE), (10, {}), (None, {})],
    ids=["not-drafted", "short-of-its-largest", "drafted-its-largest", "no-drafter"],
)
def test_a_loaded_drafter_owes_its_gather_until_its_largest_draft(rig, rows, owed):
    """Free memory shows the scratch once the drafter has drafted its largest
    batch, and a drafter switched off grows it no further."""
    assert rm._owed_gather(_Loaded(_config(TENSOR), rows))[0] == owed


def test_a_secondary_is_refused_the_memory_a_loaded_drafter_still_owes(
    rig, monkeypatch
):
    """A model pinned to CUDA0 beside the tensor-split primary: refused while
    the primary has not drafted its largest batch, admitted once it has."""
    primary = _Loaded(_config(TENSOR), 4)
    monkeypatch.setattr(factory, "get_backend", lambda: primary)
    model = SimpleNamespace(
        name="pinned",
        path="/pinned.gguf",
        n_ctx=100,
        mmproj_path=None,
        main_gpu=0,
        split_mode="none",
    )
    pinned = schema_config(model=model)
    need = rm.need_by_device(pinned)[0]
    assert need == 10**9 + 1000 * 100
    free = need + GiB + 50 * MiB  # room for it, not for the gather beside it
    total = 24123 * MiB
    monkeypatch.setattr(
        rm,
        "gpu_devices",
        lambda: [
            {"index": 0, "name": "CUDA0", "free_bytes": free, "total_bytes": total},
            {"index": 1, "name": "CUDA1", "free_bytes": total, "total_bytes": total},
        ],
    )
    ok, why, facts = rm.admission_check(pinned)
    assert ok is False
    assert "0.07 GB for the drafter's gather" in why
    assert "qwen3.8-27b-cuda-tensor 0.07 GB" in why
    assert facts["perDevice"]["0"]["owedBytes"] == CUDA0
    primary.rows = 10
    ok, why, _ = rm.admission_check(pinned)
    assert ok, why
