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

from conftest import (
    EOG,
    FakeCtx,
    FakeSampler,
    FakeSpec,
    engine_with as _engine_with,
    make_request as _req,
)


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

    def memory_seq_pos_max(self, seq):
        return -1  # nothing held: the drafter's copy and the target's agree


def _bare_drafter():
    from inference.speculative_dflash import DFlashDrafter

    d = object.__new__(DFlashDrafter)
    d.enabled = True
    d.disabled_reason = ""
    d.h_failures = 0
    d.h_forgotten = 0
    d._resume, d.h_lost, d.h_resumed = {}, 0, 0
    d._originals = {}
    d.target = None
    d.ctx = _Ctx()
    d.selector_top_k = 0  # the first kind
    d.rows_drafted = 0
    d.processed = []
    d.process = lambda batch: d.processed.append(batch)
    return d


def test_the_attachment_injects_after_good_decodes_and_mirrors_every_kv_op():
    """Every KV op reaches the drafter -- except a position SHIFT, which it
    answers by forgetting the seq (its K-shift aborts the process: reproduced
    by a probe, 2026-10-14)."""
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


@pytest.mark.parametrize("create_fails", [False, True], ids=["moved", "create-fails"])
def test_a_context_rebuild_moves_the_drafter_to_the_new_context(create_fails):
    """The drafter's context points into the target's: it is released BEFORE
    the target's context is dropped and built again against the new one
    after. A drafter that cannot follow is switched off; the rebuild itself
    never fails for it."""
    from types import SimpleNamespace

    from inference.backends.llama_cpp_backend import LlamaCppBackend
    from conftest import make_config

    order = []
    b = LlamaCppBackend(make_config())
    new_ctx = object()

    def rebuild():
        order.append("rebuild")
        b._primary_instance._ctx = new_ctx

    def create(ctx):
        order.append(("create", ctx))
        if create_fails:
            raise RuntimeError("no room")

    b._primary_instance = SimpleNamespace(_ctx=object(), rebuild_context=rebuild)
    b._spec = SimpleNamespace(
        release_ctx=lambda: order.append("release"),
        create_ctx=create,
        disable=lambda why: order.append(("disable", why)),
    )
    b._pin_batched_heads = lambda: ({}, {})
    b._rebuild_batched_context()
    assert order[:3] == ["release", "rebuild", ("create", new_ctx)]
    assert order[3:] == (
        [("disable", "rebuild failed: no room")] if create_fails else []
    )
    assert b._h_context_refreshes == 1


def test_covered_rows_skips_a_seq_the_drafter_lost():
    from inference.speculative_dflash import covered_rows

    pos_max = {0: 4, 1: 9, 2: -1}.__getitem__
    rows = [(5, [0]), (6, [0]), (12, [1]), (13, [1]), (0, [2]), (1, [2])]
    assert covered_rows(rows, pos_max) == [0, 1, 4, 5], "seq 1 has a gap at 10"


# ── config ────────────────────────────────────────────────────────────


def test_dflash_config_rules():
    from core.config import Config
    from conftest import (
        BATCHED_MODEL as _BATCHED_MODEL,
        raw_config as _cfg,
    )

    ok = Config.model_validate(
        _cfg(
            {
                **_BATCHED_MODEL,
                "speculative_type": "dflash",
                "speculative_draft_model": "/m/dflash.gguf",
            },
        )
    )
    assert ok.model.speculative_n_max == 3
    assert ok.model.speculative_draft_cache_type == "q8_0"
    with pytest.raises(ValueError, match="speculative_draft_model"):
        Config.model_validate(_cfg({**_BATCHED_MODEL, "speculative_type": "dflash"}))
    with pytest.raises(ValueError, match="only 'dflash'"):
        Config.model_validate(
            _cfg(
                {**_BATCHED_MODEL, "speculative_type": "eagle3",
                 "speculative_draft_model": "/m/d.gguf"},  # fmt: skip
            )
        )


class _OuroBatch:
    """ouro_llama's Batch as draft() uses it: n_tokens() and pos(i)
    are calls (2026-12-11: the drafter's tests ran on the fork's batch shape
    until the fork left)."""

    def __init__(self, rows):
        self.rows = rows

    def reset(self):
        self.rows.clear()

    def n_tokens(self):
        return len(self.rows)

    def pos(self, i):
        return self.rows[i][1]

    def add_token(self, token, pos, seqs, logits):
        self.rows.append((token, pos, tuple(seqs), logits))


def test_every_row_of_a_plain_draft_is_an_output_the_anchor_included():
    """The first kind. Live 2026-10-02: with the anchor row's logits off,
    llama.cpp dropped it before the drafter's last layer; the non-causal block
    then predicted one position behind ([t1, t1, t2]) and acceptance fell from
    54% to 20%."""
    from types import SimpleNamespace

    d = _bare_drafter()
    rows = []
    d._b_draft = _OuroBatch(rows)
    d.n_batch = 64
    d.mask = 999
    # ouro_llama.compat's context: a failed decode stops the draft after building
    d.ctx = SimpleNamespace(decode=lambda batch: 1, memory_seq_rm=lambda *a: True)
    d.h_failures = 0
    d.draft([(4, 50, 7, 3)])
    assert rows == [
        (7, 50, (4,), True),
        (999, 51, (4,), True),
        (999, 52, (4,), True),
        (999, 53, (4,), True),
    ]


def test_a_plain_drafter_reads_each_mask_rows_own_logits():
    """Every drafter without a selector (Muse's among them) drafts the argmax
    of each mask row, read at that row's own output index. One row behind is
    the 2026-10-02 symptom reached by another route (drafts [t1, t1, t2],
    acceptance 54 % -> 20 %); speed only, so nothing else would notice."""
    import ctypes
    from types import SimpleNamespace

    d = _bare_drafter()
    d._b_draft = _OuroBatch([])
    d.n_batch, d.mask, d.n_vocab = 64, 999, 200
    held = []  # the rows' buffers, alive until the draft has read them

    def logits_of_row(i):  # row i's best token is 100 + i
        buf = (ctypes.c_float * 200)()
        buf[100 + i] = 1.0
        held.append(buf)
        return ctypes.cast(buf, ctypes.POINTER(ctypes.c_float))

    cut = []
    d.ctx = SimpleNamespace(
        decode=lambda batch: 0,
        get_logits_ith=logits_of_row,
        memory_seq_rm=lambda *a: cut.append(a),
    )
    # rows: seq 4's anchor 0 and masks 1-3, seq 5's anchor 4 and mask 5
    assert d.draft([(4, 50, 7, 3), (5, 20, 8, 1)]) == {4: [101, 102, 103], 5: [105]}
    assert cut == [(4, 50, -1), (5, 20, -1)], "the mask blocks are removed again"


# ── drafting by load (model.speculative_max_streams, 2026-11-29) ──────
# On Qwen3.8-27B on Metal the drafter gave 1.2-1.9x at 1 to 4 streams and
# took 6 to 17% away at 8 and 16: a verify step is n_max + 1 rows a stream.
# The owner: "Is using the drafter a decision LLMvp could potentially make on
# the fly based on waiting requests?" It is made each step.


def test_drafting_stands_down_past_the_stream_limit_and_takes_up_again():
    from conftest import make_slot as _slot

    ctx = FakeCtx()
    a, b = FakeSampler([10, 11, 12, 13, 14, 15]), FakeSampler([20, EOG])
    eng = _engine_with(ctx, samplers={"a": a, "b": b})
    spec = FakeSpec(drafts=[[12, 13, 14]])
    eng._spec = spec
    eng.options.spec_max_streams = 1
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
    from conftest import (
        BATCHED_MODEL as _BATCHED_MODEL,
        raw_config as _cfg,
    )

    drafter = {**_BATCHED_MODEL, "speculative_type": "dflash",
               "speculative_draft_model": "/m/d.gguf"}  # fmt: skip
    assert Config.model_validate(_cfg(drafter)).model.speculative_max_streams is None
    ok = Config.model_validate(_cfg({**drafter, "speculative_max_streams": 4}))
    assert ok.model.speculative_max_streams == 4
    with pytest.raises(ValueError, match="speculative_max_streams"):
        Config.model_validate(_cfg({**drafter, "speculative_max_streams": 0}))


# ── the block by load (model.speculative_scheme, 2026-11-29) ──────────
# A decode step's cost rises in flats by the rows in the whole batch, and a
# verify step writes streams x (block + 1) rows: on Qwen3.8-27B on an M1
# Ultra, 4 a block paid best for one stream, 3 for two, 1 for four, none
# from five. The owner: "Could you build the plumbing generally so that we
# could measure any model on any machine and find a scheme for the setup?"


def _two_writing(spec, a_tokens, b_tokens):
    from conftest import make_slot as _slot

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
    from conftest import (
        BATCHED_MODEL as _BATCHED_MODEL,
        raw_config as _cfg,
    )

    drafter = {**_BATCHED_MODEL, "speculative_type": "dflash",
               "speculative_draft_model": "/m/d.gguf"}  # fmt: skip
    ok = Config.model_validate(
        _cfg({**drafter, "speculative_n_max": 4,
                         "speculative_scheme": [4, 3, 1, 1]})  # fmt: skip
    )
    assert ok.model.speculative_scheme == [4, 3, 1, 1]
    assert Config.model_validate(_cfg(drafter)).model.speculative_scheme is None
    with pytest.raises(ValueError, match="speculative_n_max"):
        Config.model_validate(_cfg({**drafter, "speculative_scheme": [4]}))
    with pytest.raises(ValueError, match="empty"):
        Config.model_validate(_cfg({**drafter, "speculative_scheme": []}))
    with pytest.raises(ValueError, match="both say where drafting stops"):
        Config.model_validate(
            _cfg({**drafter, "speculative_scheme": [3],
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
    """And walks its lattice, read through ouro_llama's context and batch
    (2026-12-09; until then a selector drafter was refused on ouro_llama,
    which kept the Qwen 3.8 drafter on the fork)."""
    import ctypes
    from types import SimpleNamespace

    import numpy as np

    d = _bare_drafter()
    d.selector_top_k = 2
    d.n_embd_dec = 16
    rows = []
    d._b_draft = _OuroBatch(rows)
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
    # one stream may take three drafts, the other has room for one
    out = d.draft([(4, 50, 7, 3), (5, 20, 8, 1)])
    assert [r[:3] for r in rows] == [
        (7, 50, (4,)), (999, 51, (4,)), (999, 52, (4,)), (999, 53, (4,)),
        (8, 20, (5,)), (999, 21, (5,)), (999, 22, (5,)), (999, 23, (5,)),
    ]  # fmt: skip
    assert not any(r[3] for r in rows), "no row an output: the walk reads no logits"
    assert out == {4: [71, 80, 90], 5: [71]}, "each takes what it asked for"
    assert cut == [(4, 50, -1), (5, 20, -1)], "the mask blocks are removed again"
    # what the meta backend's gather has grown to under tensor split
    # (LlamaCppBackend.drafter_rows, core/resident_models.py _owed_gather)
    assert d.rows_drafted == 8
    d.draft([(4, 50, 7, 1)])
    assert d.rows_drafted == 8, "the most rows any draft held"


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


# ── the injection: raw target features, one decode (fused since b11058) ──
# (fused_injection, the legacy encode-then-decode path and the fork's ctypes
# batch went with the fork on 2026-12-11: every ouro bundle is past b11058.)


def _process_drafter(layers=(2, 14), n_tgt=4, n_dec=3):
    """A drafter over ouro_llama-shaped doubles: the target's layer inputs (layer
    L, row r, col c = L*1000 + r*10 + c), an inject batch that records what it
    is given, a context that records each decode."""
    import ctypes
    from types import SimpleNamespace

    import numpy as np

    from inference.speculative_dflash import DFlashDrafter

    d = object.__new__(DFlashDrafter)
    d.layers = list(layers)
    d.n_embd_tgt, d.n_embd_dec = n_tgt, n_dec
    d.n_embd_enc = len(layers) * n_tgt
    d.n_swa = 0  # no window: each chunk's trim keeps everything
    d.n_batch, d.n_ubatch = 4, 2
    d._feat, d.h_skipped_rows, d.h_injected_rows = None, 0, 0
    d._resume, d.h_resumed = {}, 0
    feats = {
        lid: np.array(
            [[lid * 1000 + r * 10 + c for c in range(n_tgt)] for r in range(8)],
            dtype=np.float32,
        )
        for lid in layers
    }
    d.target = SimpleNamespace(
        get_embeddings_layer_inp=lambda lid: feats[lid].ctypes.data_as(
            ctypes.POINTER(ctypes.c_float)
        )
    )

    class _Inject:  # ouro_llama's Batch, as _inject uses it
        def reset(self):
            self.rows = []

        def add_embeddings(self, chunk, positions, seqs, logits):
            self.rows.append(
                (np.asarray(chunk).copy(), list(positions), list(seqs), list(logits))
            )

    d._b_inject = _Inject()
    d.injected = []
    d.ctx = SimpleNamespace(decode=lambda b: d.injected.append(list(b.rows)) or 0)
    d._pos_max = lambda seq: -1
    return d


def _target_batch(n, seq=3):
    """A target batch as ouro_llama's batch reports its rows (positions, seq
    counts, seq ids)."""
    from types import SimpleNamespace

    return SimpleNamespace(rows=lambda: (list(range(n)), [1] * n, [[seq]] * n))


def test_the_injection_decodes_the_raw_features_layer_major_per_row():
    """llama.cpp >= b11058: the inject batch is n_embd_enc wide and holds the
    target features, layer-major per row -- one decode, no encode. (Pinned on
    the fork's ctypes batch until 2026-12-11.)"""
    d = _process_drafter()
    d.process(_target_batch(3))
    assert [len(r[0][1]) for r in d.injected] == [2, 1]  # chunked by n_ubatch
    first, second = d.injected[0][0], d.injected[1][0]
    assert first[0].shape == (2, 8) and first[2] == [3] and first[3] == [False] * 2
    # row 0: layer 2 cols 0..3, then layer 14 cols 0..3
    assert list(first[0][0]) == [2000, 2001, 2002, 2003, 14000, 14001, 14002, 14003]
    assert list(first[0][1]) == [2010, 2011, 2012, 2013, 14010, 14011, 14012, 14013]
    assert list(second[0][0]) == [2020, 2021, 2022, 2023, 14020, 14021, 14022, 14023]
    assert first[1] == [0, 1] and second[1] == [2]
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
    d._resume = {}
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
    """The trim was only on the fork's path, and ouro_llama became the default
    binding on 2026-12-09: a drafter with a pinned head (Kippa, 29k tokens)
    then ran without the 2026-12-02 fix. Found 2026-12-10 while planning the
    fork's removal."""
    d = _process_drafter()
    trims = []
    d._trim = lambda seqs: trims.append(list(seqs))
    d.process(_target_batch(3))
    assert [r[0][1] for r in d.injected] == [[0, 1], [2]], "two chunks of n_ubatch (2)"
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
    d.enabled, d.disabled_reason = True, ""
    d.n_embd_enc, d.n_ubatch = 8, 2
    d.h_failures = d.h_bridged_rows = d.h_injected_rows = 0
    d._resume, d.h_resumed = {}, 0
    kv_end = {3: 99}
    decoded = []

    class _Inject:  # ouro_llama's Batch: reset + add_embeddings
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


# ── a seq the drafter lost is taken up again (2026-12-14) ─────────────
# muse-glimmer-30b-cuda, a session that drops earlier reasoning: every turn is
# cut back to its boundary. After the first turn longer than the drafter
# keeps (its window and a margin, _trim), the cut emptied the drafter's copy
# of the seat, covered_rows then asked for position 0, and the seat decoded
# plainly for the rest of the session (103 tok/s, then 56-58).


class _PosCache:
    """A cache by sequence positions, as llama.cpp keeps one for these ops:
    rm / cp / add over a position range, and a decode that takes a row of a
    sequence it holds only at the position right after its end (an empty
    sequence takes any position)."""

    def __init__(self):
        self.held: dict = {}  # seq -> set of positions
        self.bad_decodes = 0

    def memory_seq_rm(self, seq, p0, p1):
        hi = float("inf") if p1 < 0 else p1
        self.held[seq] = {p for p in self.held.get(seq, ()) if not p0 <= p < hi}
        return True

    def memory_seq_cp(self, src, dst, p0, p1):
        lo, hi = max(0, p0), float("inf") if p1 < 0 else p1
        got = {p for p in self.held.get(src, ()) if lo <= p < hi}
        self.held.setdefault(dst, set()).update(got)

    def memory_seq_add(self, seq, p0, p1, delta):
        hi = float("inf") if p1 < 0 else p1
        self.held[seq] = {
            p + delta if p0 <= p < hi else p for p in self.held.get(seq, ())
        }

    def memory_seq_div(self, *a):
        raise AssertionError("not used")

    def memory_seq_keep(self, *a):
        raise AssertionError("not used")

    def memory_clear(self, *a):
        self.held.clear()

    def memory_seq_pos_max(self, seq):
        return max(self.held.get(seq) or {-1})

    def memory_seq_pos_min(self, seq):
        return min(self.held.get(seq) or {-1})

    def place(self, rows) -> int:
        firsts: dict = {}
        for pos, seqs in rows:
            for q in seqs:
                firsts.setdefault(q, pos)
        for q, pos in firsts.items():
            if self.held.get(q) and pos != self.memory_seq_pos_max(q) + 1:
                self.bad_decodes += 1
                return -1  # llama.cpp: "Y = X + 1"
        for pos, seqs in rows:
            for q in seqs:
                self.held.setdefault(q, set()).add(pos)
        return 0


class _TargetBatch:
    """A target decode's batch: rows() as ouro_llama's batch reports them."""

    def __init__(self, positions, seq):
        self.positions, self.seq = list(positions), seq

    def rows(self):
        n = len(self.positions)
        return self.positions, [1] * n, [[self.seq]] * n


def _lost_rig(window=8):
    """The real drafter's attachment, injection and trim over two _PosCaches
    (the target's and the drafter's own) and a target whose every layer input
    is zeros."""
    import ctypes

    import numpy as np

    from inference.speculative_dflash import DFlashDrafter

    target = _PosCache()
    feats = np.zeros((4096, 2), dtype=np.float32)
    target.get_embeddings_layer_inp = lambda lid: feats.ctypes.data_as(
        ctypes.POINTER(ctypes.c_float)
    )

    def target_decode(batch):
        return target.place([(p, [batch.seq]) for p in batch.positions])

    target.decode = target_decode

    own = _PosCache()

    class _Inject:
        def reset(self):
            self.rows = []

        def add_embeddings(self, chunk, positions, seqs, logits):
            self.rows.extend((int(p), list(seqs)) for p in positions)

    own.decode = lambda batch: own.place(batch.rows)

    d = object.__new__(DFlashDrafter)
    d.enabled, d.disabled_reason = True, ""
    d.layers, d.n_embd_tgt, d.n_embd_enc = [2], 2, 2
    d.n_batch = d.n_ubatch = 4096
    d.n_swa = window
    d._feat, d._b_inject = None, _Inject()
    d.h_uncovered = d.h_injected_rows = d.h_skipped_rows = d.h_failures = 0
    d.h_forgotten = d.h_trimmed = d.h_lost = d.h_resumed = d.h_restarted = 0
    d.n_max, d.h_drafted, d.h_accepted, d.h_steps, d.h_by_kind = 3, 0, 0, 0, {}
    d._resume, d._originals = {}, {}
    d.target, d.ctx = None, own
    d._attach(target)
    return d, target, own


def _decode(target, seq, start, n):
    assert target.decode(_TargetBatch(range(start, start + n), seq)) == 0


def test_a_seat_cut_back_past_the_drafters_window_is_covered_again():
    from inference.speculative_dflash import TRIM_MARGIN

    d, target, own = _lost_rig(window=8)
    _decode(target, 0, 0, 40)  # a head and a prompt
    _decode(target, 0, 40, 360)  # a long thought: the drafter keeps its window
    assert d.covered(0, 400)
    assert own.memory_seq_pos_min(0) == 400 - (8 + TRIM_MARGIN)
    target.memory_seq_rm(0, 50, -1)  # the turn is put back to its boundary
    target.memory_seq_rm(0, 50, -1)  # and the next turn purges to it again
    assert own.memory_seq_pos_max(0) == -1 and not d.covered(0, 50)
    assert d.h_lost == 1 and d._resume == {0: 50}
    _decode(target, 0, 50, 12)  # the next turn prefills from the boundary
    assert own.held[0] == set(range(50, 62)), "the rows from the cut on"
    assert d.covered(0, 62) and d.h_resumed == 1 and not d._resume
    assert own.bad_decodes == 0 and d.h_skipped_rows == 0 and d.h_failures == 0
    assert d.stats()["lost_seqs"] == 1 and d.stats()["resumed_seqs"] == 1


def _image_rig():
    """_lost_rig with an M-RoPE image on seq 0: text at 0-19, the image's
    cells all at 20 and its positions to 30, and the engine's answer to where
    a seq's next row lands (BatchedEngine.next_row) for that record: seq 0
    and its spare 9 resume at 30 when their KV ends at 20."""
    d, target, own = _lost_rig(window=64)
    d.next_row = lambda seq, end: 30 if (seq in (0, 9) and end == 20) else end + 1
    _decode(target, 0, 0, 20)  # the text before the image
    target.held[0].add(20)  # the image's cells, all at its first position

    def mrope_place(rows):  # llama.cpp under M-RoPE: above the KV's end
        for pos, seqs in rows:
            for q in seqs:
                target.held.setdefault(q, set()).add(pos)
        return 0

    return d, target, own, mrope_place


def test_an_image_whose_positions_outrun_its_cells_leaves_the_seat_covered():
    """M-RoPE (2026-12-21, the engine's MediaGap): the target holds every cell
    of the image at its first position and ends THERE until the next row,
    while bridge() gave the drafter a row a position. A mirrored op at that
    moment (a rollback to the image's end, a turn checkpoint copied onto a
    spare) found the drafter's copy past the target's end and dropped it as
    lost, and the seat was never covered again. The engine's record says
    where the next row lands, and the copy that ends right before it is the
    seq's."""
    d, target, own, mrope_place = _image_rig()
    d.bridge(0, 20, 30)  # mtmd's new n_past: 30
    assert d.covered(0, 30)
    target.memory_seq_rm(0, 30, -1)  # a rollback to the image's end
    target.memory_seq_cp(0, 9, -1, -1)  # a checkpoint onto a spare
    assert d.covered(0, 30) and d.h_lost == 0 and not d._resume
    assert own.memory_seq_pos_max(9) == 29
    target.place = mrope_place
    _decode(target, 0, 30, 4)  # the next rows land past the image
    assert d.covered(0, 34) and own.bad_decodes == 0 and d.h_skipped_rows == 0


def test_a_seat_lost_at_an_image_is_taken_up_again_at_the_images_end():
    """A seq the drafter lost while the target's KV ends at an image's cells
    resumes at the image's end, where the target's next row lands. At the
    row after the KV's end (the image's first position + 1) no row ever
    came, and the seat decoded plainly for the rest of its life."""
    d, target, own, mrope_place = _image_rig()
    # no bridge: the drafter never saw the image, its copy ends at 19
    target.memory_seq_rm(0, 30, -1)  # any mirrored op on the seq
    assert d._resume == {0: 30} and d.h_lost == 1
    target.place = mrope_place
    _decode(target, 0, 30, 4)
    assert d.covered(0, 34) and d.h_resumed == 1 and own.bad_decodes == 0


def test_a_restart_at_an_image_resumes_at_the_images_end():
    """BatchedEngine._splice_stale_body restarts a seat whose body ends on an
    image: the drafter takes it up at the image's end, as on a loss."""
    d, target, own, mrope_place = _image_rig()
    d.bridge(0, 20, 30)
    d.restart(0)
    assert d._resume == {0: 30} and own.memory_seq_pos_max(0) == -1
    target.place = mrope_place
    _decode(target, 0, 30, 3)
    assert d.covered(0, 33)


def test_a_copy_past_the_target_that_no_image_explains_is_dropped():
    """Only a recorded image explains a drafter copy that runs past the
    target's KV end. Rows the drafter holds for any other reason (a mirror
    gone wrong) are stale: the seq is lost and taken up again at the target's
    next row, as before images (it heals itself)."""
    d, target, own = _lost_rig(window=64)
    d.next_row = lambda seq, end: end + 1  # the engine: no image on any seat
    _decode(target, 0, 0, 20)
    own.held[0].update(range(20, 25))  # five rows the target never wrote
    target.memory_seq_rm(0, 30, -1)  # a mirrored op with nothing to cut
    assert own.memory_seq_pos_max(0) == -1 and d._resume == {0: 20}
    _decode(target, 0, 20, 4)
    assert d.covered(0, 24) and own.bad_decodes == 0


def test_a_head_forked_beneath_a_cut_does_not_strand_the_seat():
    """A cut past the drafter's window, then the head spliced in beneath it (a
    session turn at another effort): the drafter's copy is the head's, which
    ends long before the target's. It is dropped, and the seat taken up at
    the target's next position."""
    d, target, own = _lost_rig(window=8)
    _decode(target, 5, 0, 20)  # the head's sequence
    target.memory_seq_rm(0, 0, -1)
    target.memory_seq_cp(5, 0, -1, -1)  # a seat forks it
    _decode(target, 0, 20, 400)
    target.memory_seq_rm(0, 60, -1)
    target.memory_seq_rm(0, 0, 20)  # the splice: the head span out ...
    target.memory_seq_cp(5, 0, -1, -1)  # ... and the head's cells in
    assert own.memory_seq_pos_max(0) == -1 and d._resume == {0: 60}
    _decode(target, 0, 60, 5)
    assert d.covered(0, 65) and own.bad_decodes == 0 and d.h_skipped_rows == 0


def test_a_forgotten_shift_is_covered_again_at_the_new_end():
    """The drafter forgets a shifted seq rather than shift its own cache; its
    stated intent was that fresh rows cover it again, which nothing did."""
    d, target, own = _lost_rig(window=8)
    _decode(target, 0, 0, 100)
    target.memory_seq_rm(0, 10, 40)  # a window slide: the middle out ...
    target.memory_seq_add(0, 40, 100, -30)  # ... and the tail down
    assert d.h_forgotten == 1 and d._resume == {0: 70}
    _decode(target, 0, 70, 3)
    assert d.covered(0, 73) and d.h_resumed == 1


def test_ops_that_keep_the_drafter_in_step_lose_nothing():
    """A rejected draft's rows cut, a seat cleared and forked again, a cut
    inside what the drafter keeps: no seq is lost, nothing is dropped."""
    d, target, own = _lost_rig(window=64)
    _decode(target, 5, 0, 20)
    target.memory_seq_cp(5, 0, -1, -1)
    _decode(target, 0, 20, 30)
    target.memory_seq_rm(0, 47, -1)  # three rejected draft rows
    assert d.covered(0, 47)
    target.memory_seq_rm(0, 30, -1)  # a cut the drafter still holds
    assert d.covered(0, 30)
    target.memory_seq_rm(0, 0, -1)
    target.memory_seq_cp(5, 0, -1, -1)
    assert d.covered(0, 20)
    assert d.h_lost == 0 and not d._resume and d.h_failures == 0
