"""DFlash speculative decoding in the batched engine (2026-10-02).

The engine drafts k tokens per covered DECODING stream, appends them after the
stream's last token, then samples row by row and keeps going while the sampled
token IS the next draft (llama-server's sample-and-accept, distribution
preserving). Positions are booked before each token is consumed and rows past
the last consumed token are rolled back -- mirrored onto the drafter's KV by
the attachment. Driven with fakes: no llama_cpp, no GPU.
"""

from __future__ import annotations

import pytest

from tests.test_batched_engine import (
    EOG,
    FakeCtx,
    FakeSampler,
    _engine_with,
    _req,
)


class FakeSpec:
    enabled = True
    n_max = 3

    def __init__(self, drafts=(), covered=True, raise_on_draft=False):
        self.drafts = [list(d) for d in drafts]
        self.cov = covered
        self.raise_on_draft = raise_on_draft
        self.items = []
        self.records = []
        self.kinds = []

    def covered(self, seq, n_past):
        return self.cov

    def draft(self, items):
        if self.raise_on_draft:
            raise RuntimeError("drafter blew up")
        self.items.append(list(items))
        out = {}
        for seq, n_past, last, k in items:
            out[seq] = self.drafts.pop(0)[:k] if self.drafts else []
        return out

    def record(self, drafted, accepted, kind="default"):
        self.records.append((drafted, accepted))
        self.kinds.append(kind)


def _running(spec, script, *, max_tokens=16, decode_script=None):
    """A stream past prefill: prompt [100,101,102] on seq 0 at positions 2..4,
    first sampled token 10 (the stream's last_token)."""
    ctx = FakeCtx(decode_script)
    sampler = FakeSampler([10, *script])
    eng = _engine_with(ctx, samplers={"a": sampler})
    eng._spec = spec
    req = _req("a", [100, 101, 102], max_tokens=max_tokens)
    req._stream_id = "a"
    eng._admit(req)
    eng._step()  # prefill; samples 10
    return eng, ctx, sampler, req


def test_full_acceptance_emits_every_draft_plus_the_bonus_token():
    spec = FakeSpec(drafts=[[11, 12, 13]])
    eng, ctx, sampler, req = _running(spec, [11, 12, 13, 14])
    eng._step()
    assert ctx.decoded_batches[1] == [
        (10, 5, (0,), True),
        (11, 6, (0,), True),
        (12, 7, (0,), True),
        (13, 8, (0,), True),
    ]
    s = eng._streams["a"]
    assert sampler.sampled_at[1:] == [0, 1, 2, 3]
    assert s.completion_tokens == [10, 11, 12, 13, 14]
    assert s.last_token == 14 and s.n_past == 9
    assert s.slot.input_ids[-4:] == [10, 11, 12, 13]
    assert ctx.seq_rm_calls == [], "nothing to roll back"
    assert spec.records == [(3, 3)]
    assert spec.items == [[(0, 5, 10, 3)]]


def test_a_rejected_draft_rolls_back_the_rows_past_the_correction():
    spec = FakeSpec(drafts=[[11, 99, 98]])
    eng, ctx, sampler, req = _running(spec, [11, 12, 15])
    eng._step()
    s = eng._streams["a"]
    assert s.completion_tokens == [10, 11, 12]
    assert s.last_token == 12
    assert s.n_past == 7, "history: 10@5, 11@6; 12 is not fed yet"
    assert ctx.seq_rm_calls == [(0, 7, -1)]
    assert s.slot.input_ids[-2:] == [10, 11]
    assert spec.records == [(3, 1)]
    eng._step()  # the next step feeds 12 at 7 (drafts exhausted -> plain)
    assert ctx.decoded_batches[2][0] == (12, 7, (0,), True)


def test_eog_inside_an_accepted_run_books_the_position_before_it():
    spec = FakeSpec(drafts=[[11, EOG, 13]])
    eng, ctx, sampler, req = _running(spec, [11, EOG])
    eng._step()
    assert req.out.done and req.out.error is None
    assert "a" not in eng._streams
    slot = req.slot
    assert slot.n_tokens == 7, "10@5 and 11@6 are history; EOG never is"
    assert ctx.seq_rm_calls == [(0, 7, -1)]
    assert spec.records == [(3, 2)]


def test_drafts_never_run_past_the_stream_budget():
    spec = FakeSpec(drafts=[[11, 12, 13]])
    # budget 3: 10 is already out, so at most 3 - 1 - 1 = 1 draft
    eng, ctx, sampler, req = _running(spec, [11, 12], max_tokens=3)
    eng._step()
    assert spec.items == [[(0, 5, 10, 1)]]
    assert req.out.done, "10, 11, 12 = the whole budget"
    assert req.slot._last_end_reason == "length"


def test_an_uncovered_seq_decodes_plainly():
    spec = FakeSpec(drafts=[[11, 12, 13]], covered=False)
    eng, ctx, sampler, req = _running(spec, [11])
    eng._step()
    assert ctx.decoded_batches[1] == [(10, 5, (0,), True)]
    assert spec.items == [] and spec.records == []


def test_kv_pressure_rolls_the_drafts_back_with_the_step():
    spec = FakeSpec(drafts=[[11, 12, 13]])
    eng, ctx, sampler, req = _running(spec, [11, 12, 13, 14], decode_script=[0, 1])
    eng._step()  # pressure: every row of the step (drafts included) is undone
    assert ctx.seq_rm_calls[0] == (0, 5, -1)
    # nothing left to shrink, so the ladder force-windows the stream -- at the
    # position BEFORE the step, with no drafted token left in its history
    assert req.out.done and req.slot._last_end_reason == "kv_pressure_truncated"
    assert req.slot.n_tokens == 5
    assert req.slot.input_ids[-1] == 102
    assert spec.records == []


def test_a_drafter_exception_never_fails_the_stream():
    spec = FakeSpec(raise_on_draft=True)
    eng, ctx, sampler, req = _running(spec, [11])
    eng._step()
    assert ctx.decoded_batches[1] == [(10, 5, (0,), True)]
    assert eng._streams["a"].completion_tokens == [10, 11]


# ── the attachment: decode hook + KV mirror (no model) ───────────────


class _Ctx:
    def __init__(self, ret=0):
        self.ret = ret
        self.calls = []

    def decode(self, batch):
        self.calls.append(("decode", batch))
        return self.ret

    def memory_seq_rm(self, *a):
        self.calls.append(("rm", a))
        return True

    def memory_seq_cp(self, *a):
        self.calls.append(("cp", a))

    def memory_seq_add(self, *a):
        self.calls.append(("add", a))

    def memory_seq_div(self, *a):
        self.calls.append(("div", a))

    def memory_seq_keep(self, *a):
        self.calls.append(("keep", a))

    def memory_clear(self, *a):
        self.calls.append(("clear", a))


def _bare_drafter():
    from inference.speculative_dflash import DFlashDrafter

    d = object.__new__(DFlashDrafter)
    d.enabled = True
    d.disabled_reason = ""
    d.h_failures = 0
    d.h_forgotten = 0
    d._originals = {}
    d.target = None
    d.ctx = _Ctx()
    d.processed = []
    d.process = lambda batch: d.processed.append(batch)
    return d


def test_the_attachment_injects_after_good_decodes_and_mirrors_every_kv_op():
    """Every KV op reaches the drafter -- except a position SHIFT, which it
    answers by forgetting the seq (its K-shift aborts the process: 2026-10-14,
    dev/kshift_split_probe.py)."""
    d = _bare_drafter()
    tgt = _Ctx()
    d._attach(tgt)
    assert tgt.decode("B1") == 0 and d.processed == ["B1"]
    tgt.ret = 1
    assert tgt.decode("B2") == 1 and d.processed == ["B1"], "no inject on pressure"
    tgt.memory_seq_rm(3, 10, -1)
    tgt.memory_seq_cp(8, 3, -1, -1)
    tgt.memory_seq_add(3, 20, 40, -10)
    tgt.memory_seq_div(5, 0, 64, 2)
    tgt.memory_clear(True)
    assert d.ctx.calls == [
        ("rm", (3, 10, -1)),
        ("cp", (8, 3, -1, -1)),
        ("rm", (3, 0, -1)),  # the shift: forgotten, never replayed
        ("rm", (5, 0, -1)),
        ("clear", (True,)),
    ]
    assert ("add", (3, 20, 40, -10)) in tgt.calls, "the target still shifts"
    assert d.h_forgotten == 2
    d._detach()
    tgt.memory_seq_rm(1, 0, -1)
    assert len(d.ctx.calls) == 5, "detached: no more mirroring"
    assert type(tgt).decode is _Ctx.decode and "decode" not in vars(tgt)


def test_a_process_fault_never_reaches_the_target_and_eventually_disables():
    from inference.speculative_dflash import MAX_FAILURES

    d = _bare_drafter()

    def boom(batch):
        raise RuntimeError("inject failed")

    d.process = boom
    tgt = _Ctx()
    d._attach(tgt)
    for _ in range(MAX_FAILURES):
        assert tgt.decode("B") == 0
    assert not d.enabled and "inject failed" in d.disabled_reason


def test_covered_rows_skips_a_seq_the_drafter_lost():
    from inference.speculative_dflash import covered_rows

    pos_max = {0: 4, 1: 9, 2: -1}.__getitem__
    rows = [(5, [0]), (6, [0]), (12, [1]), (13, [1]), (0, [2]), (1, [2])]
    assert covered_rows(rows, pos_max) == [0, 1, 4, 5], "seq 1 has a gap at 10"


# ── config ────────────────────────────────────────────────────────────


def test_dflash_config_rules():
    from core.config import Config
    from tests.test_batched_engine import _BATCHED_MODEL_FLAGS, _cfg

    ok = Config.model_validate(
        _cfg(
            "batched",
            {
                **_BATCHED_MODEL_FLAGS,
                "speculative_type": "dflash",
                "speculative_draft_model": "/m/dflash.gguf",
            },
        )
    )
    assert ok.model.speculative_n_max == 3
    assert ok.model.speculative_draft_cache_type == "q8_0"
    with pytest.raises(ValueError, match="batched"):
        Config.model_validate(
            _cfg(
                "pool",
                {"speculative_type": "dflash", "speculative_draft_model": "/m/d.gguf"},
            )
        )
    with pytest.raises(ValueError, match="speculative_draft_model"):
        Config.model_validate(
            _cfg("batched", {**_BATCHED_MODEL_FLAGS, "speculative_type": "dflash"})
        )
    with pytest.raises(ValueError, match="only 'dflash'"):
        Config.model_validate(
            _cfg(
                "batched",
                {**_BATCHED_MODEL_FLAGS, "speculative_type": "eagle3",
                 "speculative_draft_model": "/m/d.gguf"},  # fmt: skip
            )
        )


def test_every_draft_row_is_an_output_the_anchor_included():
    """Live 2026-10-02: with the anchor row's logits off, llama.cpp dropped it
    before the drafter's last layer; the non-causal block then predicted one
    position behind ([t1, t1, t2]) and acceptance fell from 54% to 20%."""
    from types import SimpleNamespace

    d = _bare_drafter()
    rows = []

    class _B:
        def __init__(self):
            self.batch = SimpleNamespace(n_tokens=0, pos=[0] * 64)

        def reset(self):
            self.batch.n_tokens = 0
            rows.clear()

        def add_token(self, token, pos, seqs, logits):
            self.batch.pos[self.batch.n_tokens] = pos
            self.batch.n_tokens += 1
            rows.append((token, pos, tuple(seqs), logits))

    d._b_draft = _B()
    d.n_batch = 64
    d.mask = 999
    d.ctx = SimpleNamespace(ctx=object(), memory_seq_rm=lambda *a: True)
    d._lc = SimpleNamespace(llama_decode=lambda ctx, batch: 1)  # stop after building
    d.h_failures = 0
    d.draft([(4, 50, 7, 3)])
    assert rows == [
        (7, 50, (4,), True),
        (999, 51, (4,), True),
        (999, 52, (4,), True),
        (999, 53, (4,), True),
    ]


# ── drafting by load (model.speculative_max_streams, 2026-11-29) ──────
# On Qwen3.8-27B on Metal the drafter gave 1.2-1.9x at 1 to 4 streams and
# took 6 to 17% away at 8 and 16: a verify step is n_max + 1 rows a stream.
# The owner: "Is using the drafter a decision LLMvp could potentially make on
# the fly based on waiting requests?" It is made each step.


def test_drafting_stands_down_past_the_stream_limit_and_takes_up_again():
    from tests.test_batched_engine import _slot

    ctx = FakeCtx()
    a, b = FakeSampler([10, 11, 12, 13, 14, 15]), FakeSampler([20, EOG])
    eng = _engine_with(ctx, samplers={"a": a, "b": b})
    spec = FakeSpec(drafts=[[12, 13, 14]])
    eng._spec, eng._spec_max_streams = spec, 1
    ra = _req("a", [100, 101], max_tokens=16, slot=_slot(0))
    ra._stream_id = "a"
    rb = _req("b", [200, 201], max_tokens=16, slot=_slot(1))
    rb._stream_id = "b"
    eng._admit(ra)
    eng._admit(rb)
    eng._step()  # both prefill; a samples 10, b samples 20
    eng._step()  # two streams writing, the limit is one: no draft asked
    assert spec.items == [] and eng.h_draft_stand_downs == 1
    assert "b" not in eng._streams, "b ended on its second token"
    eng._step()  # one stream left: it drafts
    assert spec.items == [[(0, 5, 11, 3)]]
    assert eng._streams["a"].completion_tokens == [10, 11, 12, 13, 14, 15]
    assert eng.h_draft_stand_downs == 1, "only the step with two writing"
    eng._spec = None  # health() reads a real drafter's stats
    h = eng.health()
    assert h["draft_max_streams"] == 1 and h["draft_stand_downs"] == 1


def test_no_limit_drafts_at_any_load_and_a_limit_below_one_is_refused():
    from core.config import Config
    from tests.test_batched_engine import _BATCHED_MODEL_FLAGS, _cfg

    drafter = {**_BATCHED_MODEL_FLAGS, "speculative_type": "dflash",
               "speculative_draft_model": "/m/d.gguf"}  # fmt: skip
    assert (
        Config.model_validate(_cfg("batched", drafter)).model.speculative_max_streams
        is None
    )
    ok = Config.model_validate(
        _cfg("batched", {**drafter, "speculative_max_streams": 4})
    )
    assert ok.model.speculative_max_streams == 4
    with pytest.raises(ValueError, match="speculative_max_streams"):
        Config.model_validate(
            _cfg("batched", {**drafter, "speculative_max_streams": 0})
        )


# ── the block by load (model.speculative_scheme, 2026-11-29) ──────────
# A decode step's cost rises in flats by the rows in the whole batch, and a
# verify step writes streams x (block + 1) rows: on Qwen3.8-27B on an M1
# Ultra, 4 a block paid best for one stream, 3 for two, 1 for four, none
# from five. The owner: "Could you build the plumbing generally so that we
# could measure any model on any machine and find a scheme for the setup?"


def _two_writing(spec, a_tokens, b_tokens):
    from tests.test_batched_engine import _slot

    ctx = FakeCtx()
    a, b = FakeSampler(a_tokens), FakeSampler(b_tokens)
    eng = _engine_with(ctx, samplers={"a": a, "b": b})
    eng._spec = spec
    ra = _req("a", [100, 101], max_tokens=16, slot=_slot(0))
    ra._stream_id = "a"
    rb = _req("b", [200, 201], max_tokens=16, slot=_slot(1))
    rb._stream_id = "b"
    eng._admit(ra)
    eng._admit(rb)
    return eng, ctx


def test_a_scheme_drafts_the_block_for_the_streams_writing():
    spec = FakeSpec(drafts=[[11], [21], [13, 14, 15]])
    eng, ctx = _two_writing(spec, [10, 11, 12, 13, 14, 15, 16], [20, EOG])
    eng.set_draft_scheme([3, 1])
    eng._step()  # both prefill; a samples 10, b samples 20
    eng._step()  # two writing: one draft each
    assert spec.items[0] == [(0, 4, 10, 1), (1, 4, 20, 1)]
    assert "b" not in eng._streams, "b ended on its second token"
    eng._step()  # one writing: three
    assert spec.items[1] == [(0, 6, 12, 3)]
    assert eng._streams["a"].completion_tokens == [10, 11, 12, 13, 14, 15, 16]
    assert eng.h_draft_stand_downs == 0
    prof = eng.step_profile()
    assert prof["2,1"]["steps"] == 1 and prof["2,1"]["tokens"] == 2
    assert prof["2,1"]["rows"] == 4, "two streams, the last token and one draft each"
    assert prof["1,3"] == {**prof["1,3"], "steps": 1, "tokens": 4, "rows": 4}
    assert set(prof) == {"2,1", "1,3"}, "the prefill step is not profiled"


def test_a_scheme_stands_down_past_its_end_and_at_a_zero():
    spec = FakeSpec(drafts=[[12, 13, 14]])
    eng, _ = _two_writing(spec, [10, 11, 12, 13, 14, 15], [20, EOG])
    eng.set_draft_scheme([3])  # drafting stops at two streams writing
    eng._step()
    eng._step()
    assert spec.items == [] and eng.h_draft_stand_downs == 1
    eng._step()
    assert spec.items == [[(0, 5, 11, 3)]]
    assert eng.step_profile()["2,0"]["tokens"] == 1, "a wrote 11; b's end is no token"

    spec = FakeSpec(drafts=[[12, 13, 14]])
    eng, _ = _two_writing(spec, [10, 11, 12, 13, 14, 15], [20, EOG])
    eng.set_draft_scheme([3, 0])
    eng._step()
    eng._step()
    assert spec.items == [] and eng.h_draft_stand_downs == 1
    eng._step()
    assert spec.items == [[(0, 5, 11, 3)]]


def test_set_draft_scheme_holds_every_block_to_the_drafters_n_max():
    eng, _ = _two_writing(FakeSpec(), [10], [20])
    with pytest.raises(ValueError, match="n_max"):
        eng.set_draft_scheme([4])  # FakeSpec.n_max is 3
    with pytest.raises(ValueError, match="n_max"):
        eng.set_draft_scheme([])
    with pytest.raises(ValueError, match="n_max"):
        eng.set_draft_scheme([2, -1])
    eng.set_draft_scheme((3, 2, 1))
    assert eng._spec_scheme == (3, 2, 1)
    assert eng._block_for(2, 3) == 2 and eng._block_for(4, 3) == 0
    assert eng._block_for(1, 2) == 2, "and never past the drafter's own n_max"
    eng.set_draft_scheme(None)
    assert eng._block_for(9, 3) == 3, "no scheme: n_max at any load"
    eng._spec = None
    assert eng.health()["draft_scheme"] is None


def test_the_step_profile_starts_again_on_reset_and_leaves_out_prefill():
    spec = FakeSpec(drafts=[[11, 12, 13]])
    eng, ctx, sampler, req = _running(spec, [11, 12, 13, 14])
    assert eng.step_profile() == {}, "the step that prefilled is not booked"
    eng._step()
    got = eng.step_profile(reset=True)
    assert list(got) == ["1,3"] and got["1,3"]["tokens"] == 4
    assert got["1,3"]["seconds"] >= 0 and got["1,3"]["tokens_per_second"] is not None
    assert eng.step_profile() == {}


def test_a_scheme_in_the_config_is_checked_against_n_max_and_the_stream_limit():
    from core.config import Config
    from tests.test_batched_engine import _BATCHED_MODEL_FLAGS, _cfg

    drafter = {**_BATCHED_MODEL_FLAGS, "speculative_type": "dflash",
               "speculative_draft_model": "/m/d.gguf"}  # fmt: skip
    ok = Config.model_validate(
        _cfg("batched", {**drafter, "speculative_n_max": 4,
                         "speculative_scheme": [4, 3, 1, 1]})  # fmt: skip
    )
    assert ok.model.speculative_scheme == [4, 3, 1, 1]
    assert (
        Config.model_validate(_cfg("batched", drafter)).model.speculative_scheme is None
    )
    with pytest.raises(ValueError, match="speculative_n_max"):
        Config.model_validate(_cfg("batched", {**drafter, "speculative_scheme": [4]}))
    with pytest.raises(ValueError, match="empty"):
        Config.model_validate(_cfg("batched", {**drafter, "speculative_scheme": []}))
    with pytest.raises(ValueError, match="both say where drafting stops"):
        Config.model_validate(
            _cfg("batched", {**drafter, "speculative_scheme": [3],
                             "speculative_max_streams": 2})  # fmt: skip
        )


def test_the_drafter_counts_acceptance_by_the_block_it_drafted():
    d = _bare_drafter()
    d.n_max = 4
    d.selector_top_k = 0
    for name in ("h_drafted", "h_accepted", "h_steps", "h_uncovered",
                 "h_injected_rows", "h_skipped_rows"):  # fmt: skip
        setattr(d, name, 0)
    d.h_by_kind, d.h_by_block = {}, {}
    for drafted, accepted in ((4, 4), (4, 1), (1, 1), (1, 0), (1, 1)):
        d.record(drafted, accepted)
    by = d.stats()["by_block"]
    assert by["4"] == {"verify_steps": 2, "accepted": 5, "accept_rate": 0.625,
                       "tokens_per_step": 3.5, "accepted_hist": [0, 1, 0, 0, 1]}  # fmt: skip
    assert by["1"]["accepted_hist"] == [1, 2] and by["1"]["accept_rate"] == 0.6667


# ── DFlash2: a selector, a lattice, equal blocks (2026-11-29) ─────────
# The Qwen3.8-27B drafter of z-lab is the second kind. Two things about it
# were found on the machine: its graph aborts the PROCESS when the blocks of
# a draft batch are not all the same length (models/dflash2.cpp), and its
# draft is a walk of the selector's lattice, where the first kind took each
# row's argmax.


def _lattice_row(cands, table, width=16):
    """One nextn row: the candidates, then the scores of each candidate
    given the candidate taken before it (table[pred][cand])."""
    import numpy as np

    row = np.zeros(width, dtype=np.float32)
    k = len(cands)
    row[:k] = cands
    for pred in range(k):
        row[k + pred * k : k + (pred + 1) * k] = table[pred]
    return row


def test_the_lattice_walk_follows_the_best_score_given_the_token_before():
    import numpy as np

    from inference.speculative_dflash import walk_lattice

    rows = np.stack(
        [
            np.zeros(16, dtype=np.float32),  # the anchor's row: nothing to read
            # after the anchor every predecessor row is the same table
            _lattice_row([70, 71], [[0.1, 0.9], [0.1, 0.9]]),
            # 71 was taken (candidate 1): its row says 80; candidate 0's said 81
            _lattice_row([80, 81], [[0.2, 0.8], [0.7, 0.3]]),
            _lattice_row([90, 91], [[0.6, 0.4], [0.1, 0.5]]),
        ]
    )
    assert walk_lattice(rows, 1, 3, 2) == [71, 80, 90]
    assert walk_lattice(rows, 1, 1, 2) == [71]
    # each row's own best candidate, read without the one before, differs
    assert [int(r[int(np.argmax(r[2:4]))]) for r in rows[1:]] != [71, 80, 90]


def test_a_selector_drafter_makes_every_block_the_same_length():
    import ctypes
    from types import SimpleNamespace

    import numpy as np

    d = _bare_drafter()
    d.selector_top_k = 2
    d.n_embd_dec = 16
    rows = []

    class _B:
        def __init__(self):
            self.batch = SimpleNamespace(n_tokens=0, pos=[0] * 64)

        def reset(self):
            self.batch.n_tokens = 0
            rows.clear()

        def add_token(self, token, pos, seqs, logits):
            self.batch.pos[self.batch.n_tokens] = pos
            self.batch.n_tokens += 1
            rows.append((token, pos, tuple(seqs), logits))

    d._b_draft = _B()
    d.n_batch = 64
    d.mask = 999
    cut = []
    d.ctx = SimpleNamespace(ctx=object(), memory_seq_rm=lambda *a: cut.append(a))
    block = [
        np.zeros(16, dtype=np.float32),
        _lattice_row([70, 71], [[0.1, 0.9], [0.1, 0.9]]),
        _lattice_row([80, 81], [[0.2, 0.8], [0.7, 0.3]]),
        _lattice_row([90, 91], [[0.6, 0.4], [0.1, 0.5]]),
    ]
    lattice = np.ascontiguousarray(np.stack(block + block))
    d._lc = SimpleNamespace(
        llama_decode=lambda ctx, batch: 0,
        llama_get_embeddings_nextn=lambda ctx: lattice.ctypes.data_as(
            ctypes.POINTER(ctypes.c_float)
        ),
    )
    # one stream may take three drafts, the other has room for one
    out = d.draft([(4, 50, 7, 3), (5, 20, 8, 1)])
    assert [r[:3] for r in rows] == [
        (7, 50, (4,)), (999, 51, (4,)), (999, 52, (4,)), (999, 53, (4,)),
        (8, 20, (5,)), (999, 21, (5,)), (999, 22, (5,)), (999, 23, (5,)),
    ]  # fmt: skip
    assert out == {4: [71, 80, 90], 5: [71]}, "each takes what it asked for"
    assert cut == [(4, 50, -1), (5, 20, -1)], "the mask blocks are removed again"


def test_a_selector_drafter_walks_its_lattice_on_ouro_llama_too():
    """2026-12-09 (ouro_llama became the default binding): the same draft, read
    through ouro_llama's context and batch. Until then a selector drafter was
    refused on this binding, which kept the Qwen 3.8 drafter on the fork."""
    import ctypes
    from types import SimpleNamespace

    import numpy as np

    d = _bare_drafter()
    d._ouro = True
    d.selector_top_k = 2
    d.n_embd_dec = 16
    rows = []

    class _B:  # ouro_llama.compat.CompatBatch: n_tokens() and pos(i) are calls
        def reset(self):
            rows.clear()

        def n_tokens(self):
            return len(rows)

        def pos(self, i):
            return rows[i][1]

        def add_token(self, token, pos, seqs, logits):
            rows.append((token, pos, tuple(seqs), logits))

    d._b_draft = _B()
    d.n_batch = 64
    d.mask = 999
    cut = []
    block = [
        np.zeros(16, dtype=np.float32),
        _lattice_row([70, 71], [[0.1, 0.9], [0.1, 0.9]]),
        _lattice_row([80, 81], [[0.2, 0.8], [0.7, 0.3]]),
        _lattice_row([90, 91], [[0.6, 0.4], [0.1, 0.5]]),
    ]
    lattice = np.ascontiguousarray(np.stack(block + block))
    d.ctx = SimpleNamespace(
        decode=lambda batch: 0,
        get_embeddings_nextn=lambda: lattice.ctypes.data_as(
            ctypes.POINTER(ctypes.c_float)
        ),
        memory_seq_rm=lambda *a: cut.append(a),
    )
    d._lc = None  # nothing on this path may reach for the fork
    out = d.draft([(4, 50, 7, 3), (5, 20, 8, 1)])
    assert len(rows) == 8 and all(
        r[3] for r in rows
    ), "equal blocks, every row an output"
    assert out == {4: [71, 80, 90], 5: [71]}
    assert cut == [(4, 50, -1), (5, 20, -1)]


def test_a_bundle_that_cannot_be_asked_reads_the_selector_from_the_file():
    """llama.cpp writes the key under the file's architecture; a first-kind
    drafter's file has none."""
    from inference.speculative_dflash import selector_in_metadata

    assert (
        selector_in_metadata(
            {"dflash2.selector_top_k": "8", "dflash2.block_size": "16"}
        )
        == 8
    )
    assert selector_in_metadata({"dflash.block_size": "16"}) == 0
    assert selector_in_metadata({"x.selector_top_k": "not a number"}) == 0
    assert selector_in_metadata(None) == 0


def test_each_verify_step_is_counted_under_its_stream_kind():
    spec = FakeSpec(drafts=[[11, 12, 13]])
    eng, ctx, sampler, req = _running(spec, [11, 12, 13, 14])
    eng._step()
    assert spec.kinds == [req.persona or "default"]


def test_stats_split_acceptance_by_kind():
    """2026-10-03: the pooled rate could not say whether vision answers draft
    as well as prose; the stats line now carries both."""
    d = _bare_drafter()
    d.n_max = 3
    d.h_drafted = d.h_accepted = d.h_steps = 0
    d.h_uncovered = d.h_injected_rows = d.h_skipped_rows = 0
    d.h_by_kind = {}
    for acc in (3, 3, 1):
        d.record(3, acc, "default")
    for acc in (0, 2):
        d.record(3, acc, "vision")
    st = d.stats()
    assert st["accepted"] == 9 and st["verify_steps"] == 5
    v = st["by_kind"]["vision"]
    assert v["drafted"] == 6 and v["accepted"] == 2 and v["accept_rate"] == 0.3333
    assert v["tokens_per_step"] == 2.0, "(2 accepted + 2 bonus) / 2 steps"
    assert v["accepted_hist"] == [1, 0, 1, 0]
    assert st["by_kind"]["default"]["accepted_hist"] == [0, 1, 0, 2]


# ── 2026-10-10: llama.cpp fused the injection (b10355 -> b11058) ──────


def test_fused_injection_follows_the_binding_version_and_the_override():
    from inference.speculative_dflash import fused_injection

    assert fused_injection("0.3.46") is False
    assert fused_injection("0.4.0") is True and fused_injection("0.4.2") is True
    assert fused_injection("1.0.0") is True and fused_injection("") is False
    assert fused_injection("0.3.46", "1") is True
    assert fused_injection("0.4.2", "0") is False


class _FakeLC:
    """The low-level calls process() makes, over ctypes-backed buffers."""

    def __init__(self, layers, n_tgt, n_dec):
        import ctypes

        import numpy as np

        self.ct, self.np = ctypes, np
        self.n_tgt, self.n_dec = n_tgt, n_dec
        # target layer inputs: layer L, row r, col c = L*1000 + r*10 + c
        self.layer_arrays = {
            lid: np.array(
                [[lid * 1000 + r * 10 + c for c in range(n_tgt)] for r in range(8)],
                dtype=np.float32,
            )
            for lid in layers
        }
        self.encoded = []  # (n_tokens) per llama_encode
        self.decoded = []  # embd rows seen by each llama_decode
        self._enc_out = None

    def llama_get_embeddings_layer_inp(self, ctx, lid):
        return self.layer_arrays[lid].ctypes.data_as(self.ct.POINTER(self.ct.c_float))

    def llama_batch(self):
        from types import SimpleNamespace

        return SimpleNamespace(n_tokens=0, embd=None)

    def llama_encode(self, ctx, enc):
        m = enc.n_tokens
        self.encoded.append(m)
        # the encoder's output: n_dec wide, value = 7 + row
        self._enc_out = self.np.array(
            [[7 + r] * self.n_dec for r in range(m)], dtype=self.np.float32
        )
        return 0

    def llama_get_embeddings_nextn(self, ctx):
        return self._enc_out.ctypes.data_as(self.ct.POINTER(self.ct.c_float))

    def llama_decode(self, ctx, inj):
        self.decoded.append((inj.n_tokens, list(inj.embd[: inj.n_tokens * inj._width])))
        return 0


def _process_drafter(fused, layers=(2, 14), n_tgt=4, n_dec=3):
    import ctypes
    from types import SimpleNamespace

    from inference.speculative_dflash import DFlashDrafter

    d = object.__new__(DFlashDrafter)
    d.layers = list(layers)
    d.n_embd_tgt, d.n_embd_dec = n_tgt, n_dec
    d.n_embd_enc = len(layers) * n_tgt
    d.fused_inject = fused
    d.n_batch, d.n_ubatch = 4, 2
    d._feat, d.h_skipped_rows, d.h_injected_rows = None, 0, 0
    d._lc = _FakeLC(layers, n_tgt, n_dec)
    d.ctx = SimpleNamespace(ctx="DFT")
    d.target = SimpleNamespace(ctx="TGT")
    d._pos_max = lambda seq: -1
    width = d.n_embd_enc if fused else n_dec
    seq_rows = [(ctypes.c_int32 * 2)() for _ in range(4)]
    inj = SimpleNamespace(
        embd=(ctypes.c_float * (4 * width))(),
        pos=(ctypes.c_int32 * 4)(),
        n_seq_id=(ctypes.c_int32 * 4)(),
        seq_id=seq_rows,
        logits=(ctypes.c_int8 * 4)(),
        n_tokens=0,
        _width=width,
    )
    d._b_inject = SimpleNamespace(batch=inj)
    return d


def _target_batch(n):
    from types import SimpleNamespace

    return SimpleNamespace(
        batch=SimpleNamespace(
            n_tokens=n, pos=list(range(n)), n_seq_id=[1] * n, seq_id=[[3]] * n
        )
    )


def test_fused_injection_decodes_the_raw_features_with_no_encode():
    """llama.cpp >= b11058: the inject batch is n_embd_enc wide and holds the
    target features, layer-major per row -- one decode, no llama_encode."""
    d = _process_drafter(fused=True)
    d.process(_target_batch(3))
    assert d._lc.encoded == [], "the fused path never calls llama_encode"
    assert [n for n, _ in d._lc.decoded] == [2, 1]  # chunked by n_ubatch
    rows = d._lc.decoded[0][1]
    # row 0: layer 2 cols 0..3, then layer 14 cols 0..3
    assert rows[:8] == [2000, 2001, 2002, 2003, 14000, 14001, 14002, 14003]
    assert rows[8:16] == [2010, 2011, 2012, 2013, 14010, 14011, 14012, 14013]
    assert d._lc.decoded[1][1][:8] == [
        2020,
        2021,
        2022,
        2023,
        14020,
        14021,
        14022,
        14023,
    ]
    assert d.h_injected_rows == 3


def test_legacy_injection_encodes_then_decodes_the_encoder_output():
    """llama.cpp b10355 (fork 0.3.46): encode the features, decode the
    n_embd_dec-wide encoder output -- unchanged."""
    d = _process_drafter(fused=False)
    d.process(_target_batch(3))
    assert d._lc.encoded == [2, 1]
    assert d._lc.decoded[0][1] == [7, 7, 7, 8, 8, 8]
    assert d._lc.decoded[1][1] == [7, 7, 7]
    assert d.h_injected_rows == 3


def test_bridge_keeps_a_seq_covered_across_rows_the_hook_never_saw():
    """mtmd's atomic image decode (M-RoPE / non-causal models) writes past the
    decode hook; bridge() gives the drafter a row per position it took, with no
    features, so the seq stays covered and later rows are injected as usual."""
    import numpy as np

    from inference.speculative_dflash import DFlashDrafter

    d = object.__new__(DFlashDrafter)
    d.enabled = True
    d.ctx = object()
    d.n_embd_enc = 4
    d.h_bridged_rows = 0
    kv_end = {3: 99}
    calls = []
    d._pos_max = lambda seq: kv_end.get(seq, -1)
    d._fail = lambda msg: calls.append(("fail", msg))

    def inject(rows, positions, seqs):
        calls.append(
            (
                rows.shape,
                list(positions),
                [list(s) for s in seqs],
                float(np.abs(rows).sum()),
            )
        )
        for pos, ss in zip(positions, seqs):
            for s in ss:
                kv_end[s] = max(kv_end.get(s, -1), pos)

    d._inject = inject
    d.bridge(3, 100, 116)  # an image of 16 positions right after the KV end
    assert calls == [((16, 4), list(range(100, 116)), [[3]] * 16, 0.0)]
    assert kv_end[3] == 115 and d.h_bridged_rows == 16
    calls.clear()
    d.bridge(5, 10, 20)  # a seq not covered up to the image: left alone
    d.bridge(3, 200, 210)  # a gap before the image: left alone
    d.bridge(3, 116, 116)  # nothing written
    assert calls == []
    d.enabled = False
    d.bridge(3, 116, 120)
    assert calls == []


def test_the_drafter_drops_what_a_seq_holds_behind_its_window():
    """Kippa, 2026-12-02: the static head stayed whole in the windowed cache
    (29,094 of its 35,072 cells, shared with every seat that forked it, so
    never reused), and three streams with a window of their own each filled
    the rest: draft and inject decodes failed with rc=1. A seq keeps its
    window and a margin; what lies behind is dropped, once it has outgrown
    that by TRIM_EVERY positions."""
    from types import SimpleNamespace

    from inference.speculative_dflash import TRIM_EVERY, TRIM_MARGIN, DFlashDrafter

    d = object.__new__(DFlashDrafter)
    d.n_swa = 100
    d.h_trimmed = 0
    held = {16: (0, 29093), 3: (29000, 29150)}  # the head, all of it; a seat
    removed = []

    def seq_rm(seq, p0, p1):
        removed.append((seq, p0, p1))
        held[seq] = (max(held[seq][0], p1), held[seq][1])
        return True

    d.ctx = SimpleNamespace(memory_seq_rm=seq_rm)
    d._pos_min = lambda s: held.get(s, (-1, -1))[0]
    d._pos_max = lambda s: held.get(s, (-1, -1))[1]
    keep = 100 + TRIM_MARGIN
    d._trim([16, 3, 16, 7])  # 7 holds nothing; 16 named twice is trimmed once
    assert removed == [(16, 0, 29094 - keep)]
    assert held[16] == (29094 - keep, 29093) and d.h_trimmed == 29094 - keep

    removed.clear()
    held[3] = (29000, 29000 + keep + TRIM_EVERY - 1)  # not yet outgrown
    d._trim([3])
    assert removed == []
    held[3] = (29000, 29000 + keep + TRIM_EVERY)
    d._trim([3])
    assert removed == [(3, 0, 29000 + TRIM_EVERY + 1)]
    assert held[3][1] - held[3][0] + 1 == keep

    removed.clear()
    d.n_swa = 0  # a drafter with no window: nothing is trimmed
    held[16] = (0, 29093)
    d._trim([16])
    assert removed == []


def test_each_injected_chunk_trims_the_seqs_it_wrote():
    d = _process_drafter(fused=True)
    trims = []
    d._trim = lambda seqs: trims.append(list(seqs))
    d.process(_target_batch(3))
    assert trims == [[3, 3], [3]]  # chunked by n_ubatch (2)


def test_each_injected_chunk_trims_the_seqs_it_wrote_on_ouro_llama_too():
    """The trim was only on the fork's path, and ouro_llama became the default
    binding on 2026-12-09: a drafter with a pinned head (Kippa, 29k tokens)
    then ran without the 2026-12-02 fix. Found 2026-12-10 while planning the
    fork's removal."""
    import ctypes
    from types import SimpleNamespace

    import numpy as np

    d = _process_drafter(fused=True)
    d._ouro, d._lc = True, None  # nothing on this path may reach for the fork
    n = 3
    feats = {
        lid: np.full((n, d.n_embd_tgt), float(lid), dtype=np.float32)
        for lid in d.layers
    }
    d.target = SimpleNamespace(
        get_embeddings_layer_inp=lambda lid: feats[lid].ctypes.data_as(
            ctypes.POINTER(ctypes.c_float)
        )
    )
    injected = []

    class _Inject:  # ouro_llama.compat.CompatBatch, as _process_ouro uses it
        def reset(self):
            self.rows = []

        def add_embeddings(self, chunk, positions, seqs, logits):
            self.rows.append((chunk.shape, list(positions), list(seqs)))

    d._b_inject = _Inject()
    d.ctx = SimpleNamespace(decode=lambda b: injected.append(list(b.rows)) or 0)
    trims = []
    d._trim = lambda seqs: trims.append(list(seqs))
    batch = SimpleNamespace(rows=lambda: ([0, 1, 2], [1, 1, 1], [[3], [3], [3]]))
    d.process(batch)
    assert [r[0][1] for r in injected] == [[0, 1], [2]], "two chunks of n_ubatch (2)"
    assert trims == [[3, 3], [3]], "each chunk trims the seqs it wrote"
    assert d.h_injected_rows == 3


def test_bridge_injects_through_ouro_llamas_batch_and_trims():
    """bridge() reached the fork's loop (self._lc, self._b_inject.batch) on
    ouro_llama too, so every image it bridged counted a drafter failure and
    the seq decoded plainly from then on. Found 2026-12-10 while planning the
    fork's removal: ouro_llama has been the default binding since 12-09."""
    from types import SimpleNamespace

    import numpy as np

    from inference.speculative_dflash import DFlashDrafter

    d = object.__new__(DFlashDrafter)
    d._ouro, d._lc = True, None  # nothing on this path may reach for the fork
    d.enabled, d.disabled_reason = True, ""
    d.n_embd_enc, d.n_ubatch = 8, 2
    d.h_failures = d.h_bridged_rows = d.h_injected_rows = 0
    kv_end = {3: 99}
    decoded = []

    class _Inject:  # ouro_llama.compat.CompatBatch: reset + add_embeddings
        def reset(self):
            self.rows = []

        def add_embeddings(self, chunk, positions, seqs, logits):
            chunk = np.asarray(chunk)
            self.rows.append(
                (
                    chunk.shape,
                    list(positions),
                    list(seqs),
                    float(np.abs(chunk).sum()),
                    list(logits),
                )
            )

    def decode(batch):
        decoded.append(list(batch.rows))
        for _, positions, seqs, _, _ in batch.rows:
            for s in seqs:
                kv_end[s] = max(kv_end.get(s, -1), *positions)
        return 0

    d._b_inject = _Inject()
    d.ctx = SimpleNamespace(
        decode=decode, memory_seq_pos_max=lambda seq: kv_end.get(seq, -1)
    )
    trims = []
    d._trim = lambda seqs: trims.append(list(seqs))

    d.bridge(3, 100, 103)  # an image of 3 positions right after the KV end
    assert d.h_failures == 0, "a bridge on ouro_llama is not a drafter failure"
    assert decoded == [
        [((2, 8), [100, 101], [3], 0.0, [False, False])],
        [((1, 8), [102], [3], 0.0, [False])],
    ], "zero rows, n_ubatch (2) at a time, no logits"
    assert kv_end[3] == 102 and d.h_bridged_rows == 3 and d.h_injected_rows == 3
    assert trims == [[3, 3], [3]], "each chunk trims the seqs it wrote"

    d.ctx.decode = lambda batch: 1  # a failed inject decode is one failure
    d.bridge(3, 103, 104)
    assert d.h_failures == 1 and d.h_bridged_rows == 3
