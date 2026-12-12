"""Admission sizes a stream against FREE cells, not the whole window.

`effective_max = min(req.max_tokens, n_ctx - total)` is a per-STREAM bound, but
under batched decode `n_ctx` budgets the SUM of live streams. Every stream can
pass its own check while their total does not — which is how a 48,318-token
generation carrying 15 complete files reached `KV cell pool exhausted` and was
discarded (2026-07-27 APEX arm).

Policy: shrink to fit; queue below a useful floor; fail outright when the
request cannot fit even once every evictable stream is gone.

The budget is only correct AT ADMISSION and goes stale as streams come and go —
that is expected, and it is why the reactive ladder (_relieve_pressure) stays.
This makes pressure rare; force-windowing makes it survivable.
"""

from __future__ import annotations

from inference.batched_engine import (
    _POOL_SLACK,
    StreamPhase,
    _AdmitVerdict,
)

from tests.test_batched_engine import (
    EOG,
    FakeCtx,
    FakeSampler,
    _engine_with,
    _req,
    _slot,
)


def _eng():
    # The factory is keyed by request_id, so every id a test admits needs one.
    return _engine_with(
        FakeCtx(decode_script=[0]),
        # Long enough to drive several _step calls; ends on EOG so a
        # natural stop is reachable as well as a budget cut.
        samplers={
            k: FakeSampler([1, 2, 3, 4, EOG]) for k in ("a", "x", "big", "small")
        },
    )


POOL = 65_536


def _seat(seq, n_ctx=POOL, pinned=False, n_tokens=2):
    slot = _slot(seq)
    slot._n_ctx = n_ctx
    slot.pinned = pinned
    slot.n_tokens = n_tokens
    return slot


def _live(eng, stream_id, seq, gen_start, budget, pinned=False):
    """Register a live stream holding `gen_start + budget` cells.

    Fields are set AFTER admission: admission itself now sizes against the
    pool, so building the fixture through it would clamp the very numbers the
    test is trying to establish.
    """
    req = _req(stream_id, [1], max_tokens=8, slot=_seat(seq, pinned=pinned))
    req._stream_id = stream_id
    eng._admit(req)
    st = eng._streams[stream_id]
    st.phase = StreamPhase.DECODING
    st.gen_start_pos = gen_start
    st.effective_max = budget
    return st


class TestOccupancyCountsEntitlement:
    def test_a_live_stream_is_counted_at_its_BUDGET_not_its_position(self):
        """Counting decoded position under-counts: a stream 500 tokens into a
        40k budget is going to take those 40k. Sizing against its current
        position is precisely how the pool oversubscribes."""
        eng = _eng()
        s = _live(eng, "a", 0, gen_start=1000, budget=40_000)
        s.n_past = 1500  # barely started
        assert eng._live_occupancy() == 41_000

    def test_a_retired_stream_stops_counting(self):
        eng = _eng()
        s = _live(eng, "a", 0, gen_start=1000, budget=40_000)
        s.phase = StreamPhase.DONE
        assert eng._live_occupancy() == 0

    def test_pinned_seats_form_the_irreducible_floor(self):
        eng = _eng()
        eng._seats = [_seat(0, pinned=True, n_tokens=5_000)]
        assert eng._pinned_occupancy() >= 5_000


class TestTheThreeVerdicts:
    def test_a_quiet_pool_admits_the_full_ask(self):
        eng = _eng()
        req = _req("x", [100], max_tokens=40_000, slot=_seat(3))
        got, verdict = eng._size_against_pool(req, n_ctx=POOL, total=100)
        assert verdict is _AdmitVerdict.ADMIT
        assert got == req.max_tokens

    def test_a_busy_pool_shrinks_rather_than_oversubscribing(self):
        """A smaller generation that COMPLETES beats a larger one that gets
        evicted, because eviction discards everything."""
        eng = _eng()
        _live(eng, "a", 0, gen_start=0, budget=50_000)
        req = _req("x", [100], max_tokens=40_000, slot=_seat(3))
        got, verdict = eng._size_against_pool(req, n_ctx=POOL, total=100)
        assert verdict is _AdmitVerdict.ADMIT
        assert got == POOL - 50_000 - _POOL_SLACK - len(req.prompt_tokens)
        assert got < req.max_tokens

    def test_a_full_pool_queues_instead_of_admitting_a_useless_budget(self):
        eng = _eng()
        _live(eng, "a", 0, gen_start=0, budget=65_000)
        req = _req("x", [100], max_tokens=40_000, slot=_seat(3))
        got, verdict = eng._size_against_pool(req, n_ctx=POOL, total=100)
        assert verdict is _AdmitVerdict.QUEUE
        assert got == 0

    def test_a_queued_prompt_logs_does_not_fit_once_a_minute(self, caplog, monkeypatch):
        """Admission re-sizes a queued request every pass; on 2026-10-02 one
        waiting prompt wrote 16,399 of the log's 27,310 lines."""
        import inference.batched_engine as be

        clock = [1000.0]
        monkeypatch.setattr(be.time, "monotonic", lambda: clock[0])
        eng = _eng()
        _live(eng, "a", 0, gen_start=0, budget=65_000)
        req = _req("x", [100], max_tokens=40_000, slot=_seat(3))
        with caplog.at_level("INFO", logger="inference.batched_engine"):
            for _ in range(50):
                assert eng._size_against_pool(req, POOL, 100)[1] is _AdmitVerdict.QUEUE
            clock[0] += be._FIT_LOG_EVERY_S
            eng._size_against_pool(req, POOL, 100)
        assert sum("does not fit" in r.message for r in caplog.records) == 2

    def test_what_can_never_fit_fails_instead_of_queueing_forever(self):
        """Pinned occupancy is irreducible — waiting cannot help, so the caller
        gets a diagnosable error rather than a silent stall."""
        eng = _eng()
        eng._seats = [_seat(0, pinned=True, n_tokens=65_000)]
        req = _req("x", [100], max_tokens=40_000, slot=_seat(3))
        _, verdict = eng._size_against_pool(req, n_ctx=POOL, total=100)
        assert verdict is _AdmitVerdict.IMPOSSIBLE

    def test_an_unknown_pool_size_keeps_the_old_per_stream_bound(self):
        eng = _eng()
        req = _req("x", [100], max_tokens=40_000, slot=_seat(3))
        got, verdict = eng._size_against_pool(req, n_ctx=0, total=100)
        assert verdict is _AdmitVerdict.ADMIT
        assert got == req.max_tokens


class TestTheQueueMakesProgress:
    def test_a_queued_request_is_admitted_once_capacity_frees(self):
        eng = _eng()
        big = _live(eng, "a", 0, gen_start=0, budget=65_000)
        req = _req("x", [100], max_tokens=40_000, slot=_seat(3))
        req._stream_id = "x"
        eng._admit(req)
        assert "x" not in eng._streams and eng._waiting == [req]

        big.phase = StreamPhase.DONE  # capacity frees
        eng._drain_waiting()
        assert "x" in eng._streams, "the drain must re-admit once room exists"
        assert eng._waiting == []

    def test_an_abandoned_request_is_dropped_from_the_queue(self):
        eng = _eng()
        _live(eng, "a", 0, gen_start=0, budget=65_000)
        req = _req("x", [100], max_tokens=40_000, slot=_seat(3))
        req._stream_id = "x"
        eng._admit(req)
        req.out.closed = True
        eng._drain_waiting()
        assert eng._waiting == []
        assert "x" not in eng._streams

    def test_the_queue_head_blocks_so_a_large_job_is_not_starved(self):
        """FIFO with a stop at the first non-fitting request: otherwise a
        stream of small asks walks past a big one indefinitely."""
        eng = _eng()
        _live(eng, "a", 0, gen_start=0, budget=65_000)
        big = _req("big", [100], max_tokens=40_000, slot=_seat(3))
        big._stream_id = "big"
        small = _req("small", [100], max_tokens=600, slot=_seat(4))
        small._stream_id = "small"
        eng._admit(big)
        eng._admit(small)
        assert eng._waiting == [big, small]
        eng._drain_waiting()  # still full — nothing moves
        assert eng._waiting == [big, small]

    def test_an_idle_pool_never_leaves_work_queued(self):
        """Guards a busy-spin: the decode loop's wake predicate includes
        _waiting, so if a queued request could sit un-admittable with no active
        streams the loop would spin. With nothing live, occupancy is the pinned
        floor, so the verdict is ADMIT or IMPOSSIBLE — never QUEUE."""
        eng = _eng()
        req = _req("x", [100], max_tokens=40_000, slot=_seat(3))
        _, verdict = eng._size_against_pool(req, n_ctx=POOL, total=100)
        assert verdict is not _AdmitVerdict.QUEUE


class TestACutIsAlwaysAnnounced:
    """Every way a generation can stop short must reach the caller.

    Found by the 2026-07-27 replay: it generated 60,138 of an admitted 60,138
    and reported `truncated: False`. The API derives truncation as
    `tokens_generated >= max_tokens`, but ADMISSION had sized the engine's
    budget (60,138) below the caller's (60,330) — so the cut landed in the gap
    and was invisible. Same shape as the force-window hole, introduced by the
    admission clamp itself.
    """

    def test_hitting_the_engine_budget_retires_as_length_not_completed(self):
        """Drives the REAL _step to its cap. An earlier version of this test
        reimplemented the decision inline and passed against a mutation that
        removed the fix entirely — proving only that the copy agreed with
        itself."""
        from inference.batched_engine import _END_LENGTH

        eng = _eng()
        req = _req("x", [100], max_tokens=2, slot=_seat(3))
        req._stream_id = "x"
        eng._admit(req)
        for _ in range(4):
            eng._step()
        st_reason = req.slot._last_end_reason
        assert st_reason == _END_LENGTH, (
            f"a generation cut at its budget must not look like a natural "
            f"stop — got {st_reason!r}"
        )
        assert req.out.done and req.out.error is None, "and it still succeeds"

    def test_a_stream_that_stops_naturally_is_not_marked_length(self):
        """EOG before the cap — the reason must stay ordinary."""
        eng = _eng()
        req = _req("x", [100], max_tokens=50, slot=_seat(3))
        req._stream_id = "x"
        eng._admit(req)
        for _ in range(6):
            eng._step()
        assert req.slot._last_end_reason != "length"

    def test_both_engine_cuts_mark_the_outcome_truncated(self):
        from core.inference import CompletionOutcome

        for reason in ("length", "kv_pressure_truncated"):
            assert CompletionOutcome(
                text="x", tokens_generated=1, end_reason=reason
            ).truncated_by_engine, reason

    def test_an_ordinary_completion_is_not_marked_truncated(self):
        from core.inference import CompletionOutcome

        for reason in ("", "completed", "final_channel_close"):
            assert not CompletionOutcome(
                text="x", tokens_generated=1, end_reason=reason
            ).truncated_by_engine, reason

    def test_the_engine_budget_can_sit_below_the_callers(self):
        """The precondition that makes the derived test insufficient — if these
        were always equal the API's arithmetic would suffice."""
        eng = _eng()
        _live(eng, "a", 0, gen_start=0, budget=50_000)
        req = _req("x", [100], max_tokens=40_000, slot=_seat(3))
        got, verdict = eng._size_against_pool(req, n_ctx=POOL, total=100)
        assert verdict is _AdmitVerdict.ADMIT
        assert got < req.max_tokens


# ── the 2026-08-24/25 wedge (3h38m, 2,288,327 no-progress decodes) ──
#
# Every request in the tests above uses a ONE-TOKEN prompt (`_req(..., [100])`),
# so the case that actually took production down — a prompt large relative to
# free cells — was untested by construction. These cover it.


def _prompt(n):
    """A prompt of n distinct tokens. The fixtures above use [100]; a
    one-token prompt cannot exercise prompt-vs-pool arithmetic at all."""
    return list(range(1000, 1000 + n))


class TestAPromptMustFitBeforeAGenerationIsSized:
    def test_the_incident_case_queues_instead_of_admitting(self):
        """Verbatim: a live stream holding 31,376 cells, then a 31,244-token
        prompt asking 8,192. Production admitted it at 2,660 and then could
        not prefill a single 2,048-row batch, forever."""
        eng = _engine_with(
            FakeCtx(decode_script=[0]),
            samplers={"a": FakeSampler([1, EOG]), "big": FakeSampler([1, EOG])},
            n_batch=2048,
        )
        eng._llama._n_ctx = POOL
        _live(eng, "a", 1, 23_184, 8_192)  # 31,376 cells entitled

        req = _req("big", _prompt(31_244), max_tokens=8_192, slot=_seat(3))
        got, verdict = eng._size_against_pool(req, POOL, 2)

        assert verdict is _AdmitVerdict.QUEUE
        assert got == 0

    def test_a_prompt_that_leaves_room_still_admits(self):
        eng = _engine_with(
            FakeCtx(decode_script=[0]),
            samplers={"a": FakeSampler([1, EOG]), "small": FakeSampler([1, EOG])},
            n_batch=2048,
        )
        eng._llama._n_ctx = POOL
        _live(eng, "a", 1, 10_000, 2_000)

        req = _req("small", _prompt(4_000), max_tokens=2_048, slot=_seat(3))
        got, verdict = eng._size_against_pool(req, POOL, 2)
        assert verdict is _AdmitVerdict.ADMIT
        assert got == 2_048


class TestThePoolSlackIsAWholeBatchNotAGuess:
    def test_slack_tracks_the_batch_size(self):
        eng = _engine_with(FakeCtx(), samplers={}, n_batch=2048)
        eng._llama._n_ctx = POOL
        assert eng._pool_slack == 2 * 2048

    def test_a_small_context_is_not_eaten_by_its_own_margin(self):
        """n_ctx 4096 with n_batch 2048 would want 4096 of slack — the whole
        pool. The cap turns that from an outage into a margin."""
        eng = _engine_with(FakeCtx(), samplers={}, n_batch=2048)
        eng._llama._n_ctx = 4096
        assert eng._pool_slack <= 4096 // 8
        assert eng._free_cells(4096) > 0

    def test_the_default_fixture_is_unchanged(self):
        """The 64/4096 fixture must keep the historical 256 so every
        assertion written against it stays honest."""
        eng = _engine_with(FakeCtx(), samplers={})
        assert eng._pool_slack == 256


class TestTheAdmissionLogNamesThePrompt:
    def test_a_shrink_prints_prompt_pool_and_residual_separately(self, caplog):
        """The old format string printed `free` for BOTH placeholders, so the
        log was self-consistent and never showed the prompt that was the whole
        story. Three distinct numbers, or the next wedge is invisible too."""
        import logging

        eng = _engine_with(
            FakeCtx(decode_script=[0]),
            samplers={"a": FakeSampler([1, EOG]), "small": FakeSampler([1, EOG])},
            n_batch=2048,
        )
        eng._llama._n_ctx = POOL
        _live(eng, "a", 1, 40_000, 8_000)

        req = _req("small", _prompt(6_000), max_tokens=8_192, slot=_seat(3))
        with caplog.at_level(logging.INFO):
            got, verdict = eng._size_against_pool(req, POOL, 2)

        assert verdict is _AdmitVerdict.ADMIT
        text = " ".join(r.getMessage() for r in caplog.records)
        assert "prompt 6000 tok" in text
        assert "residual" in text


class TestCellsHeldOutsideTheSeatsAreCounted:
    """Bands hold real cells and were counted NOWHERE before 2026-08-25.
    Under kv_unified a seq_cp shares cells, so a band pin is free while its
    source seat lives and costs everything the moment that seat is cleared."""

    def test_a_snapshot_band_counts_against_free_cells(self):
        eng = _engine_with(FakeCtx(decode_script=[0]), samplers={})
        eng._llama._n_ctx = POOL
        before = eng._free_cells(POOL)
        eng.options.extra_occupancy = lambda: 30_000
        assert eng._free_cells(POOL) == before - 30_000

    def test_media_cell_debt_counts_against_free_cells(self):
        """M-RoPE media cells beyond the position count are PHYSICAL cache
        the position-based ledger cannot see — a paddle page is 1,240
        cells that move n_past by 40, and before cell_debt the other
        1,200 were invisible to admission (the same shape as the
        2026-08-25 free-cell inflation, from the other direction)."""
        eng = _engine_with(FakeCtx(decode_script=[0]), samplers={})
        eng._llama._n_ctx = POOL
        seat = _seat(1, n_tokens=40)  # a paddle page: 40 positions...
        eng._seats.append(seat)
        before = eng._free_cells(POOL)
        seat.cell_debt = 1_200  # ...and 1,200 more physical cells
        assert eng._free_cells(POOL) == before - 1_200

    def test_a_flow_prefix_counts_against_free_cells(self):
        from inference.batched_engine import FlowPin

        eng = _engine_with(FakeCtx(decode_script=[0]), samplers={})
        eng._llama._n_ctx = POOL
        before = eng._free_cells(POOL)
        eng._flow_pins["k"] = FlowPin(key="k", seq=9, n_tokens=6_000, tokens=[])
        assert eng._free_cells(POOL) == before - 6_000

    def test_a_band_that_raises_never_breaks_the_decode_thread(self):
        def boom():
            raise RuntimeError("registry busy")

        eng = _engine_with(FakeCtx(decode_script=[0]), samplers={})
        eng._llama._n_ctx = POOL
        eng.options.extra_occupancy = boom
        assert eng._free_cells(POOL) > 0  # no exception escapes

    def test_band_pressure_queues_and_never_fails_the_caller(self):
        """A snapshot is PURGEABLE (sweep_stale_snapshots), so band pressure
        must mean 'wait', never 'impossible'. Without this asymmetry, band
        pressure turns legitimate large prompts into permanent failures."""
        eng = _engine_with(
            FakeCtx(decode_script=[0]),
            samplers={"big": FakeSampler([1, EOG])},
            n_batch=2048,
        )
        eng._llama._n_ctx = POOL
        eng.options.extra_occupancy = lambda: 60_000

        req = _req("big", _prompt(4_000), max_tokens=2_048, slot=_seat(3))
        _got, verdict = eng._size_against_pool(req, POOL, 2)
        assert verdict is _AdmitVerdict.QUEUE
        assert verdict is not _AdmitVerdict.IMPOSSIBLE


class TestOccupancySumsPerSeatRatherThanTakingAGlobalMax:
    def test_idle_pinned_seats_and_a_live_stream_all_count(self):
        eng = _engine_with(
            FakeCtx(decode_script=[0]), samplers={"a": FakeSampler([1, EOG])}
        )
        eng._llama._n_ctx = POOL
        eng._seats = [
            _seat(0, pinned=True, n_tokens=8_000),
            _seat(1, pinned=True, n_tokens=8_000),
        ]
        _live(eng, "a", 5, 12_000, 8_000)  # 20,000 on a seq with no seat

        total = eng._occupancy()
        assert total == 8_000 + 8_000 + 20_000
        # The old global-max view discarded whichever side was smaller.
        assert total > max(eng._live_occupancy(), eng._pinned_occupancy())


class TestThePoolIsNotTheStreamCeiling:
    """2026-10-12: muse on the 2x3090 allocated 327,680 cells, but `_n_ctx` is
    clamped to the per-STREAM ceiling (model_max_context 131,072) and admission
    read it as the pool. Curator sessions pinning ~126k refused a 16k prompt
    while ~196k allocated cells sat idle. The backend now records the
    allocation as `_n_ctx_pool`; each stream stays capped at its seat's window."""

    STREAM = 131_072
    ALLOC = 327_680

    def _split(self):
        eng = _eng()
        eng._llama._n_ctx = self.STREAM
        eng._llama._n_ctx_pool = self.ALLOC
        return eng

    def test_the_incident_prompt_admits_beside_the_pinned_sessions(self):
        req = _req(
            "x", _prompt(16_537), max_tokens=4_096, slot=_seat(3, n_ctx=self.STREAM)
        )
        # without the recorded allocation the pool is the stream ceiling: refused outright
        old = _eng()
        old._llama._n_ctx = self.STREAM
        old._seats = [_seat(0, n_ctx=self.STREAM, pinned=True, n_tokens=126_485)]
        assert (
            old._size_against_pool(req, self.STREAM, 16_537)[1]
            is _AdmitVerdict.IMPOSSIBLE
        )
        eng = self._split()
        eng._seats = [_seat(0, n_ctx=self.STREAM, pinned=True, n_tokens=126_485)]
        got, verdict = eng._size_against_pool(req, self.STREAM, 16_537)
        assert verdict is _AdmitVerdict.ADMIT and got == 4_096

    def test_one_stream_is_still_capped_at_its_own_window(self):
        eng = self._split()
        req = _req(
            "x", _prompt(140_000), max_tokens=512, slot=_seat(3, n_ctx=self.STREAM)
        )
        eng._admit(req)
        assert "exceeds context window (131072)" in str(req.out.error)

    def test_the_snapshot_reports_the_pool_and_the_stream_ceiling(self):
        eng = self._split()
        eng._seats = [_seat(0, n_ctx=self.STREAM), _seat(1, n_ctx=self.STREAM)]
        fields = eng.capacity_fields()
        assert (
            fields["kv_pool_tokens"] == self.ALLOC
            and fields["n_ctx_seq"] == self.STREAM
        )
        assert fields["free_cells"] == eng._free_cells(self.ALLOC)

    def test_a_refusal_names_the_pool_it_could_not_fit(self):
        eng = self._split()
        eng._seats = [_seat(0, n_ctx=self.STREAM, pinned=True, n_tokens=320_000)]
        req = _req(
            "x", _prompt(16_537), max_tokens=4_096, slot=_seat(3, n_ctx=self.STREAM)
        )
        eng._admit(req)
        assert "the 327680-cell pool" in str(req.out.error)


def test_the_backend_records_the_allocation_not_the_stream_clamp():
    from inference.backends.llama_cpp_backend import _pool_cells

    assert (
        _pool_cells(327_680, 327_680) == 327_680
    )  # kv_unified: the seq window IS the pool
    assert _pool_cells(327_680, 0) == 327_680  # window unknown: the allocation
    assert (
        _pool_cells(327_680, 23_405) == 23_405
    )  # split: a seq never reaches past its share


class TestCellsASeatSharesWithASnapshotCountOnce:
    """A seq copy under kv_unified tags cells; it never duplicates them. A seat
    forked from a snapshot (or the seat a snapshot was captured from) holds the
    very cells the snapshot band does. Counted twice, paddle's 4,096-cell pool
    read 4,950 occupied where ~2,200 were, and a session turn queued forever
    (2026-12-01; the numbers below are that run's)."""

    def _paddle(self, shared):
        eng = _engine_with(
            FakeCtx(decode_script=[0]), samplers={"t": FakeSampler([1, EOG])}
        )
        eng._llama._n_ctx = 4096
        seat = _seat(0, n_ctx=4096, pinned=True, n_tokens=2219)
        seat.static_len = 2047
        if shared:
            seat.shared_pins["m4_snapshot"] = 2219
        eng._seats = [seat]
        eng.options.extra_occupancy_by_key = lambda: {"m4_snapshot": 2219}
        req = _req("t", _prompt(17), max_tokens=160, slot=seat)
        return eng, seat, req

    def test_the_forked_session_turn_is_admitted(self):
        eng, seat, req = self._paddle(shared=True)
        assert eng._snapshot_band_net() == 0
        _got, verdict = eng._size_against_pool(req, 4096, 2219 + 17)
        assert verdict is _AdmitVerdict.ADMIT

    def test_unshared_the_pin_still_counts_in_full(self):
        eng, seat, req = self._paddle(shared=False)
        assert eng._snapshot_band_net() == 2219
        _got, verdict = eng._size_against_pool(req, 4096, 2219 + 17)
        assert verdict is _AdmitVerdict.QUEUE  # band pressure waits, never impossible

    def test_sharing_is_capped_at_what_the_seat_still_holds(self):
        eng, seat, _ = self._paddle(shared=True)
        seat.n_tokens = 2047  # only the head is left on the seat
        assert eng._snapshot_band_net() == 2219 - 2047

    def test_a_pins_head_prefix_counts_once_with_the_persona_head(self):
        # after the session ended: the seat holds only the head (static 2047),
        # the pin's first 2047 cells ARE the head's -- only its 172 own count
        eng, seat, _ = self._paddle(shared=False)
        seat.pinned, seat.n_tokens, seat.persona = False, 2047, "default"
        eng.options.extra_occupancy_by_key = lambda: {
            "m4_snapshot": {"cells": 2219, "static_len": 2047, "persona": "default"}
        }
        assert eng._snapshot_band_net() == 172
        seat.static_len = 0  # no seat holds the head: the pin carries it, once
        assert eng._snapshot_band_net() == 2219

    def test_a_cut_below_the_shared_length_ends_the_sharing_there(self):
        eng, seat, _ = self._paddle(shared=True)
        eng._seat_rm(0, 1000)
        assert seat.shared_pins == {"m4_snapshot": 1000}
        eng._seat_rm(0, 0)
        assert seat.shared_pins == {}
        assert eng._snapshot_band_net() == 2219


class TestTheQueueBackstop:
    """A queued request that does not fit while NOTHING is running cannot be
    helped by waiting: only a session ending or a purge frees cells. It is
    failed, retriably, after a grace, instead of waiting forever."""

    def _stalled(self):
        from inference.batched_engine import FlowPin

        eng = _engine_with(
            FakeCtx(decode_script=[0]),
            samplers={"w": FakeSampler([1, EOG]), "x": FakeSampler([1, EOG])},
        )
        eng._llama._n_ctx = 4096
        eng._flow_pins["k"] = FlowPin(key="k", seq=9, n_tokens=3_500, tokens=[])
        req = _req("w", _prompt(17), max_tokens=160, slot=_seat(0, n_ctx=4096))
        eng._admit(req)
        assert eng._waiting == [req]
        return eng, req

    def test_nothing_running_fails_the_head_after_the_grace(self):
        from inference.batched_engine import _STALL_GRACE_S, RetriableEngineError

        eng, req = self._stalled()
        eng._drain_waiting()
        assert eng._waiting == [req] and req.stalled_since is not None
        assert eng._queue_stalled and not req.out.done  # within the grace: waits
        req.stalled_since -= _STALL_GRACE_S + 1
        eng._drain_waiting()
        assert eng._waiting == [] and req.out.done
        assert isinstance(req.out.error, RetriableEngineError)
        assert "nothing is running" in str(req.out.error)
        assert eng.h_queue_stall_failures == 1 and not eng._queue_stalled

    def test_a_running_stream_means_wait(self):
        from inference.batched_engine import _STALL_GRACE_S

        eng, req = self._stalled()
        eng._drain_waiting()
        req.stalled_since -= _STALL_GRACE_S + 1
        _live(eng, "x", 5, 10, 10)
        eng._drain_waiting()
        assert eng._waiting == [req] and req.stalled_since is None
        assert not req.out.done and not eng._queue_stalled


class TestASharedHeadIsCountedOnce:
    """2026-11-22: Kippa's rules assistant puts a 21,621-token head under 1k
    answers. A seat is a FORK of the pinned head (memory_seq_cp) and under
    kv_unified a fork shares the head's cells — 24 forks of that head decoded
    side by side in a 32,768-cell context — but admission counted every seat
    at its full length, so a 53,248-cell pool admitted two streams and a third
    was refused as impossible. `count_shared_head_once` counts each pinned
    head once and each seat by what lies beyond its fork. It is opt-in: off,
    every number is what it was."""

    HEAD = 21_621
    POOL = 45_056  # head + 16 seats x ~1.2k + two batches

    def _eng(self, on, seats=16):
        from inference.batched_engine import PersonaHead

        eng = _engine_with(
            FakeCtx(decode_script=[0]),
            samplers={
                k: FakeSampler([1, 2, 3, 4, EOG])
                for k in ["x", *(f"s{i}" for i in range(24))]
            },
        )
        eng._n_batch = 2048
        eng._llama._n_ctx = 32_768  # one stream's ceiling
        eng._llama._n_ctx_pool = self.POOL
        eng._persona_heads = {
            "default": PersonaHead(name="default", seq=seats, tokens=[1] * self.HEAD)
        }
        eng._seats = [self._seat(i) for i in range(seats)]
        eng.options.count_shared_head_once = on
        return eng

    def _seat(self, seq, pinned=False, n_tokens=None):
        slot = _seat(seq, n_ctx=32_768, pinned=pinned, n_tokens=n_tokens or self.HEAD)
        slot.static_len = self.HEAD
        return slot

    def _answering(self, eng, i, question=40, budget=1024):
        """Seat i answering: a question appended to its fork of the head and
        an answer budget above it."""
        req = _req(f"s{i}", [1], max_tokens=8, slot=eng._seats[i])
        req._stream_id = f"s{i}"
        eng._admit(req)
        st = eng._streams[f"s{i}"]
        st.phase = StreamPhase.DECODING
        st.gen_start_pos = self.HEAD + question
        st.effective_max = budget
        return st

    def test_off_every_seat_is_counted_with_its_head_as_before(self):
        eng = self._eng(on=False)
        assert eng._pinned_occupancy() == 16 * self.HEAD
        assert eng._occupancy() == 16 * self.HEAD
        # ... which is why the pool that physically seats sixteen admits none.
        req = _req("x", _prompt(40), max_tokens=1024, slot=eng._seats[0])
        verdict = eng._size_against_pool(req, 32_768, self.HEAD + 40)[1]
        assert verdict is _AdmitVerdict.IMPOSSIBLE

    def test_on_idle_seats_cost_the_head_once(self):
        eng = self._eng(on=True)
        assert eng._pinned_occupancy() == self.HEAD
        assert eng._occupancy() == self.HEAD
        assert eng._free_cells(self.POOL) == self.POOL - self.HEAD - eng._pool_slack

    def test_on_a_live_stream_costs_what_lies_beyond_its_fork(self):
        eng = self._eng(on=True)
        for i in range(3):
            self._answering(eng, i)
        assert eng._live_occupancy() == 3 * (40 + 1024)
        assert eng._occupancy() == self.HEAD + 3 * (40 + 1024)

    def test_on_all_sixteen_seats_admit_their_full_answer(self):
        eng = self._eng(on=True)
        for i, seat in enumerate(eng._seats):
            req = _req("x", _prompt(40), max_tokens=1024, slot=seat)
            got, verdict = eng._size_against_pool(req, 32_768, self.HEAD + 40)
            assert verdict is _AdmitVerdict.ADMIT and got == 1024, i
            self._answering(eng, i)
        # Sixteen answers and their questions, and the head once.
        assert eng._occupancy() == self.HEAD + 16 * (40 + 1024)

    def test_on_the_pool_still_fills_and_then_queues(self):
        """Counting the head once frees nothing that is not free. Above the
        head and the slack this pool has 19,339 cells: eighteen answers at
        1,064 each, and 187 over. The nineteenth does not get its full ask."""
        eng = self._eng(on=True, seats=24)
        for i in range(18):
            self._answering(eng, i)
        assert eng._free_cells(self.POOL) == 187
        req = _req("x", _prompt(40), max_tokens=1024, slot=eng._seats[18])
        got, verdict = eng._size_against_pool(req, 32_768, self.HEAD + 40)
        assert verdict in (_AdmitVerdict.QUEUE, _AdmitVerdict.ADMIT)
        assert got < 1024  # shrunk or queued, never the full ask

    def test_on_a_pinned_session_keeps_what_it_added_to_the_head(self):
        eng = self._eng(on=True, seats=2)
        eng._seats[0] = self._seat(0, pinned=True, n_tokens=self.HEAD + 5_000)
        assert eng._pinned_occupancy() == self.HEAD + 5_000

    def test_on_a_seat_without_a_head_is_counted_in_full(self):
        eng = self._eng(on=True, seats=2)
        bare = _seat(1, n_ctx=32_768, pinned=True, n_tokens=3_000)
        bare.static_len = 0  # cleared without a fork: every cell is its own
        eng._seats[1] = bare
        assert eng._pinned_occupancy() == self.HEAD + 3_000

    def test_on_every_pinned_head_is_counted_reasoning_heads_too(self):
        from inference.batched_engine import PersonaHead

        eng = self._eng(on=True, seats=2)
        eng._reasoning_heads = {
            "high": PersonaHead(name="high", seq=3, tokens=[1] * self.HEAD)
        }
        assert eng._pinned_occupancy() == 2 * self.HEAD

    def test_the_setting_is_off_unless_asked_for(self):
        from core.config import ResourcesConfig
        from inference.batched_engine import EngineOptions

        assert EngineOptions().count_shared_head_once is False
        assert ResourcesConfig(cpu_threads=1).count_shared_head_once is False
