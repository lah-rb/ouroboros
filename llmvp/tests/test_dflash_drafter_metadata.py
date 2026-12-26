"""A DFlash drafter is loaded with its own metadata overrides
(model.speculative_draft_kv_overrides), attends as its file says
(dflash.attention.causal) and, with a selector, reads its lattice for every
row of a draft that asks llama.cpp for no logits -- as llama.cpp's own loop
does. (The fork's ctypes override array and its three tests went with the fork
on 2026-12-11; ouro's Model takes the overrides as a dict:
tests/test_kv_overrides.py.)"""

import ctypes
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.mark.parametrize(
    "value, causal",
    [("true", True), ("True", True), ("false", False), ("", False), (None, False)],
)
def test_the_drafter_attends_causally_only_when_its_file_says_so(value, causal):
    from inference.speculative_dflash import drafter_attends_causally

    assert drafter_attends_causally(value) is causal


class _Target:
    """The primary's context as the drafter attaches to it."""

    def __init__(self):
        self.layer_inputs = []

    def decode(self, batch):
        return 0

    def set_embeddings_layer_inp(self, layer, on):
        self.layer_inputs.append((layer, on))

    memory_seq_rm = memory_seq_cp = memory_seq_add = lambda self, *a: True
    memory_seq_div = memory_seq_keep = memory_clear = lambda self, *a: None


class _Batch:
    """ouro_llama's Batch as draft() fills it: (token, pos, seqs, logits)."""

    def __init__(self):
        self.rows = []

    def reset(self):
        self.rows.clear()

    def n_tokens(self):
        return len(self.rows)

    def pos(self, i):
        return self.rows[i][1]

    def add_token(self, token, pos, seqs, logits):
        self.rows.append((token, pos, tuple(seqs), logits))


def _drafter(binding, *, meta=None, selector=0, kv_overrides=None, n_max=3):
    """A real DFlashDrafter over the test binding's recording Model / Context /
    Batch, on a tensor-split primary; returns (drafter, what was built)."""
    from inference.speculative_dflash import DFlashDrafter
    from ouro_llama.core import UnsupportedOption

    built: dict = {"contexts": [], "batches": []}

    class _Model:
        n_vocab = 1000

        def __init__(self, path, options, kv_overrides=None):
            built["model"] = (path, options, kv_overrides)

        def target_layer_ids(self):
            return [2, 14]

        def int(self, key):
            if key == "dflash_selector_top_k" and selector is None:
                raise UnsupportedOption("this bundle cannot say")
            return {"n_embd": 64, "dflash_selector_top_k": selector, "n_swa": 0}[key]

        def special(self, name):
            return 999

        def metadata(self):
            return dict(meta or {})

    class _Context:
        """A draft decode hands its outputs to the host the way
        llama_context::decode does for a DFlash graph (one ubatch, rows in
        batch order). The graph computes the nextn slot for EVERY row: no
        step of it drops a row that is not an output. Logits are copied for
        the output rows only. The slot, MASKED, is copied for as many rows as
        there are outputs, the graph's first ones; UNMASKED, for every row.
        Host rows nothing was copied to keep what they held."""

        def __init__(self, model, options, other=None):
            self.options, self.other, self.causal = options, other, None
            self.graph = None  # the slot's rows as the graph computes them
            self.host = None  # llama.cpp's host buffer for the slot
            self.logit_rows = 0  # rows of logits copied to the host
            built["contexts"].append(self)

        def set_embeddings_nextn(self, value, masked):
            self.nextn = (value, masked)

        def set_causal_attn(self, value):
            self.causal = value

        def decode(self, batch):
            n_out = sum(1 for row in batch.rows if row[3])
            self.logit_rows += n_out
            n_slot = n_out if self.nextn[1] else batch.n_tokens()
            self.host[:n_slot] = self.graph[:n_slot]
            return 0

        def get_embeddings_nextn(self):
            return self.host.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

        def memory_seq_rm(self, *a):
            return True

    binding.module.Model = _Model
    binding.module.Context = _Context
    binding.module.Batch = lambda *a: built["batches"].append(a) or _Batch()
    target = _Target()
    primary = SimpleNamespace(
        model_options={
            "n_gpu_layers": -1,
            "split_mode": "tensor",
            "main_gpu": 1,
            "tensor_split": [1.0, 1.0],
            "use_mmap": False,
        },
        context_options={
            "n_ctx": 32768,
            "n_batch": 2048,
            "n_ubatch": 512,
            "n_seq_max": 12,
            "n_rs_seq": 4,
            "type_k": "f16",
            "type_v": "f16",
            "embeddings": True,
            "n_outputs_max": 36,  # the target's: its seats' rows and their drafts
        },
        _model=SimpleNamespace(int=lambda key: 128),
        _ctx=target,
    )
    d = DFlashDrafter(
        primary, "/m/dflash.gguf", n_max=n_max, cache_type="q8_0",
        kv_overrides=kv_overrides,
    )  # fmt: skip
    return d, built, target


def test_the_drafter_loads_where_the_target_is_and_attends_as_its_file_says(
    ouro_test_binding,
):
    """The placement trap (module docstring): a drafter not on the target's
    split mode, main gpu and tensor split aborts in graph_reserve. Its own
    metadata overrides reach its load, and its block attention is the file's
    (a causal drafter run non-causal only lowers acceptance, silently)."""
    d, built, target = _drafter(
        ouro_test_binding,
        meta={"dflash.attention.causal": "true", "dflash.block_size": "16"},
        kv_overrides={"general.name": "x"},
    )
    path, placement, overrides = built["model"]
    assert path == "/m/dflash.gguf"
    assert placement == {
        "n_gpu_layers": -1,
        "split_mode": "tensor",
        "main_gpu": 1,
        "tensor_split": [1.0, 1.0],
    }
    assert overrides == {"general.name": "x"}
    (ctx,) = built["contexts"]
    assert ctx.other is target and ctx.causal is True and d.causal is True
    assert ctx.options == {
        "n_ctx": 32768,
        "n_batch": 256,  # DRAFT_BATCH
        "n_ubatch": 256,
        "n_seq_max": 12,
        "n_rs_seq": 0,
        "type_k": "q8_0",
        "type_v": "q8_0",
        "embeddings": False,
        # not the target's 36: every row of a draft batch may be an output, and a decode that asks for more
        # logits than its context stated aborts the process
        "n_outputs_max": 0,
        "swa_full": False,
    }
    assert target.layer_inputs == [(2, True), (14, True)]
    assert built["batches"] == [(256, 2 * 128, 12), (256, 0, 12)]
    assert target._dflash is d


@pytest.mark.parametrize(
    "meta, n_max, want",
    [({}, 3, 3), ({"dflash.block_size": "4"}, 8, 3), ({}, 40, 15)],
    ids=["asked", "block-4-clamps", "default-block-16-clamps"],
)
def test_n_max_is_held_below_the_block(ouro_test_binding, meta, n_max, want):
    d, _, _ = _drafter(ouro_test_binding, meta=meta, n_max=n_max)
    assert d.n_max == want and d.causal is False


def test_a_selector_drafter_on_a_bundle_that_cannot_read_it_is_refused(
    ouro_test_binding,
):
    """It would draft each row's argmax of the wrong head: acceptance would
    only fall, silently."""
    with pytest.raises(RuntimeError, match="cannot read its selector"):
        _drafter(ouro_test_binding, meta={"qwen4.selector_top_k": 8}, selector=None)
    d, _, _ = _drafter(ouro_test_binding, selector=None)  # a plain drafter loads
    assert d.selector_top_k == 0


@pytest.mark.parametrize(
    "selector, masked", [(0, True), (8, False)], ids=["plain", "selector"]
)
def test_only_a_selector_drafter_reads_the_nextn_slot_unmasked(
    ouro_test_binding, selector, masked
):
    """Unmasked, llama.cpp copies the slot for every row, output or not; the
    first kind reads no slot and keeps the mode it always had."""
    _, built, _ = _drafter(ouro_test_binding, selector=selector)
    (ctx,) = built["contexts"]
    assert ctx.nextn == (True, masked)


def _lattice_row(cands, table, width=64):
    """One row of the slot: the candidates, then the score of each candidate
    given the candidate taken before it (table[pred][cand])."""
    row = np.zeros(width, dtype=np.float32)
    k = len(cands)
    row[:k] = cands
    for pred in range(k):
        row[k + pred * k : k + (pred + 1) * k] = table[pred]
    return row


def test_a_selector_drafter_walks_its_whole_lattice_with_no_logits_copied(
    ouro_test_binding,
):
    """Its draft rows are not outputs, so llama.cpp copies no logits to the
    host: rows x n_vocab floats a draft that the walk never read (4.97 MB for
    Qwen3.8-27B at one stream, block 4, until 2026-12-21). Every row of the
    lattice still arrives, the slot being read unmasked. Rows taken out of
    the outputs with the slot still masked would copy none of it: the walk
    would read what the host buffer held before (zeros here) and draft
    badly, which only acceptance would show."""
    d, built, _ = _drafter(ouro_test_binding, selector=2)
    (ctx,) = built["contexts"]
    block = [
        np.zeros(64, dtype=np.float32),  # the anchor's row: nothing to read
        _lattice_row([70, 71], [[0.1, 0.9], [0.1, 0.9]]),
        _lattice_row([80, 81], [[0.2, 0.8], [0.7, 0.3]]),
        _lattice_row([90, 91], [[0.6, 0.4], [0.1, 0.5]]),
    ]
    ctx.graph = np.stack(block + block)
    ctx.host = np.zeros_like(ctx.graph)
    # one stream may take three drafts, the other has room for one
    assert d.draft([(4, 50, 7, 3), (5, 20, 8, 1)]) == {4: [71, 80, 90], 5: [71]}
    assert ctx.logit_rows == 0, "no logits copied to the host"


def test_the_backend_passes_the_drafter_its_config(monkeypatch):
    from inference import speculative_dflash
    from inference.backends.llama_cpp_backend import LlamaCppBackend
    from conftest import make_config

    seen = {}

    def recording(primary, path, **kw):
        seen.update(kw, primary=primary, path=path)
        return "drafter"

    monkeypatch.setattr(speculative_dflash, "DFlashDrafter", recording)
    b = LlamaCppBackend(
        make_config(
            model_extra={
                "speculative_type": "dflash",
                "speculative_draft_model": "/m/d.gguf",
                "speculative_n_max": 5,
                "speculative_draft_cache_type": "f16",
                "speculative_draft_kv_overrides": {"general.name": "x"},
            }
        )
    )
    assert b._make_drafter("primary") == "drafter"
    assert seen == {
        "primary": "primary",
        "path": "/m/d.gguf",
        "n_max": 5,
        "cache_type": "f16",
        "kv_overrides": {"general.name": "x"},
    }


def test_a_drafter_that_fails_to_load_leaves_the_server_plain(monkeypatch):
    from inference import speculative_dflash
    from inference.backends.llama_cpp_backend import LlamaCppBackend
    from conftest import make_config

    def boom(*a, **k):
        raise RuntimeError("drafter file unreadable")

    monkeypatch.setattr(speculative_dflash, "DFlashDrafter", boom)
    cfg = make_config(
        model_extra={"speculative_type": "dflash", "speculative_draft_model": "/m/d"}
    )
    assert LlamaCppBackend(cfg)._make_drafter("primary") is None
