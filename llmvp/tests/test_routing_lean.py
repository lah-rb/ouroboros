"""The routing lean a request states (core/routing_lean.py; the operator, 2026-12-25: per request, by missions too, and a
session may span leans): what is a lean, who may run beside whom, what each cell was written at, and what is refused.
"""

import asyncio
import json
import math

import pytest

import core.config as C
from conftest import (
    EOG,
    FakeBridge,
    FakeCtx,
    FakeSampler,
    engine_with,
    make_config,
    make_request,
    make_slot,
    seat_backend,
)
from core.errors import LEAN_REFUSED, LeanRefused
from core.routing_lean import (
    RESIDENT,
    CellLeans,
    LeanRun,
    RoutingLean,
    lean_word,
    parse_lean,
    refuse_a_bundle_that_cannot,
)


class Rows:
    """The binding's Batch as the ledger reads it (ouro_llama Batch.rows), over the engine's calls."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.added = []

    def add_token(self, token, pos, seq_ids, logits):
        self.added.append((token, pos, tuple(seq_ids), bool(logits)))

    def n_tokens(self):
        return len(self.added)

    def rows(self):
        seqs = [list(s) + [0] * (2 - len(s)) for _, _, s, _ in self.added]
        return [r[1] for r in self.added], [len(r[2]) for r in self.added], seqs


class LeanCtx(FakeCtx):
    """What was decoded, and the lean in force as it was: (lean, {seq: rows})."""

    def __init__(self):
        super().__init__()
        self.loader = None
        self.passes = []

    def decode(self, batch):
        rows: dict = {}
        for _, _, seqs, _ in batch.added:
            rows[seqs[0]] = rows.get(seqs[0], 0) + 1
        self.passes.append((self.loader.lean, rows))
        return super().decode(type("B", (), {"rows": list(batch.added)}))


class Loader:
    """ouro_llama's Model of a streamed model."""

    def __init__(self, lean=0.0):
        self.lean = lean
        self.set_to = []

    def moe_stream_set_lean(self, lean):
        self.lean = lean
        self.set_to.append(lean)

    def moe_stream_counters(self):
        return {"misses": 9, "ahead_used": 2, "ahead": 4, "preloads": 1, "lean_favours_member": True}  # fmt: skip


def lean_engine(samplers, config=0.5, maximum=RESIDENT, seats=3):
    ctx, loader = LeanCtx(), Loader(config)
    ctx.loader = loader
    eng = engine_with(ctx, samplers=samplers, seats=seats)
    lean = RoutingLean("m", loader, config, maximum, True)
    lean.cells.attach(ctx)
    eng.options.lean = lean
    eng._batch = Rows()
    return eng, lean, ctx


def asks(rid, lean, seat, prompt=(100, 101)):
    req = make_request(rid, list(prompt), slot=make_slot(seat))
    req.lean = lean
    return req


def writes(n):
    return FakeSampler([10 + i for i in range(n)] + [EOG])


def loop(eng, joiners=()):
    """The decode thread's own turn: what arrived, the queue, a step."""
    for req in joiners:
        eng._join(req)
    eng._drain_waiting()
    if eng._has_active_streams():
        eng._step()


def run_out(eng, turns=60):
    while eng._streams or eng._waiting:
        turns -= 1
        assert turns, "the engine did not run out"
        loop(eng)


# ── what a lean is ───────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "said, is_", [(None, None), (0, 0.0), (0.5, 0.5), (2, 2.0), ("resident", RESIDENT)]
)
def test_a_lean_is_logits_or_resident_and_says_itself(said, is_):
    assert parse_lean(said) == is_
    assert json.loads(json.dumps(lean_word(is_))) == said


@pytest.mark.parametrize("bad", [-0.5, math.nan, True, "0.5", "exact", "", [1]])
def test_anything_else_is_no_lean(bad):
    with pytest.raises(ValueError, match="routing lean"):
        parse_lean(bad)


# ── who runs beside whom ─────────────────────────────────────────────────────


def test_a_request_runs_at_its_own_lean_and_the_next_at_the_configs():
    eng, lean, ctx = lean_engine({"a": writes(3), "b": writes(2)})
    a, b = asks("a", 0.0, 0), asks("b", 0.5, 0)
    loop(eng, [a])
    run_out(eng)
    loop(eng, [b])
    run_out(eng)
    assert [p[0] for p in ctx.passes] == [0.0] * 4 + [0.5] * 3
    assert (a.slot._last_lean, b.slot._last_lean) == (0.0, 0.5)
    assert lean.changes == 2


def test_streams_of_one_lean_generate_together():
    eng, lean, ctx = lean_engine({"a": writes(4), "b": writes(4)})
    loop(eng, [asks("a", 1.0, 0), asks("b", 1.0, 1)])
    run_out(eng)
    assert all(p == (1.0, {0: 1, 1: 1}) for p in ctx.passes[1:]), ctx.passes
    assert lean.changes == 1


def test_another_lean_waits_for_every_stream_of_this_one():
    eng, lean, ctx = lean_engine({"a": writes(2), "b": writes(5), "c": writes(1)})
    loop(eng, [asks("a", 0.5, 0), asks("b", 0.5, 1), asks("c", 0.0, 2)])
    assert set(eng._streams) and len(eng._waiting) == 1
    assert eng.lean_health()["waiting"] == 1
    run_out(eng)
    leans = [p[0] for p in ctx.passes]
    assert leans == sorted(leans, reverse=True), "c began before b had ended"
    assert all(2 not in rows for lean_, rows in ctx.passes if lean_ == 0.5)
    assert sum(1 for p in ctx.passes if p[0] == 0.0) == 2


def test_neither_lean_can_keep_the_other_waiting():
    """A steady flow of the lean in force never overtakes the one that waits: everything runs in the order it came."""
    names = ["a", "b", "c", "d", "e"]
    leans = [0.5, 0.0, 0.5, 0.5, 0.0]
    eng, _, ctx = lean_engine({n: writes(3) for n in names}, seats=5)
    order = []
    admit = eng._admit

    def seen(req):
        order.append(req.request_id)
        admit(req)

    eng._admit = seen
    for i, (name, lean) in enumerate(zip(names, leans)):
        loop(eng, [asks(name, lean, i)])
    run_out(eng)
    assert order == names
    groups = [p[0] for p in ctx.passes]
    changes = [x for i, x in enumerate(groups) if i == 0 or groups[i - 1] != x]
    assert changes == [0.5, 0.0, 0.5, 0.0]
    # c and d, of one lean and next to each other in the queue, ran together
    assert any(set(rows) == {2, 3} for _, rows in ctx.passes)


def test_an_asker_that_left_while_waiting_holds_nobody_up():
    eng, lean, _ = lean_engine({"a": writes(6), "c": writes(1)})
    gone = asks("b", 0.0, 1)
    loop(eng, [asks("a", 0.5, 0), gone])
    gone.out.closed = True
    loop(eng)  # the head of the queue has left
    c = asks("c", 0.5, 2)
    loop(eng, [c])
    assert "c" in {s.req.request_id for s in eng._streams.values()}
    run_out(eng)
    assert lean.changes == 0


def test_the_decode_loop_takes_a_newcomer_through_the_rule(monkeypatch):
    """The thread's own loop, not only this file's stand-in for it."""
    eng, _, _ = lean_engine({"a": writes(1)})
    joined = []
    monkeypatch.setattr(eng, "_join", lambda req: joined.append(req.request_id))
    eng.start()
    try:
        eng.submit(asks("a", 0.0, 0))
        for _ in range(200):
            if joined:
                break
            eng._sleep(0.01)
    finally:
        eng.shutdown()
    assert joined == ["a"]


def test_a_model_that_is_not_streamed_has_no_such_rule():
    eng = engine_with(FakeCtx(), samplers={"a": writes(2), "b": writes(2)})
    a, b = make_request("a", [1], slot=make_slot(0)), make_request("b", [1], slot=make_slot(1))  # fmt: skip
    loop(eng, [a, b])
    assert len(eng._streams) == 2 and not eng._waiting
    assert eng.lean_health() is None and a.slot._last_lean is None


# ── decodes no request asked for ─────────────────────────────────────────────


def test_a_head_is_read_at_the_configs_lean_and_beside_a_stream_at_the_streams():
    eng, lean, ctx = lean_engine({"a": writes(1), "b": writes(8)})
    loop(eng, [asks("a", 0.0, 0)])
    run_out(eng)
    eng._eval_tokens(2, 0, [5, 6, 7], "head read")
    assert ctx.passes[-1] == (0.5, {2: 3})
    loop(eng, [asks("b", 0.0, 0)])
    eng._eval_tokens(1, 0, [5, 6], "head read")
    assert ctx.passes[-1] == (0.0, {1: 2}), "the stream's lean was taken from under it"
    assert lean.cells.runs(2, 3) == [LeanRun(3, 0.5)]
    assert lean.cells.runs(1, 2) == [LeanRun(2, 0.0)]


# ── what each cell was written at ────────────────────────────────────────────


class Cells(FakeCtx):
    refuse = False

    def decode(self, batch):
        return self.decode_script.pop(0) if self.decode_script else 0

    def memory_seq_rm(self, seq, p0, p1):
        super().memory_seq_rm(seq, p0, p1)
        return not self.refuse

    def memory_seq_keep(self, seq):
        pass

    def memory_clear(self, data=True):
        pass


def ledger():
    ctx, cells = Cells(), CellLeans()
    cells.attach(ctx)

    def write(seq, start, n, lean):
        batch = Rows()
        for i in range(n):
            batch.add_token(0, start + i, [seq], False)
        cells.lean = lean
        assert ctx.decode(batch) == 0

    return ctx, cells, write


def test_the_cells_leans_follow_every_copy_cut_and_shift():
    ctx, cells, write = ledger()
    write(9, 0, 10, 1.0)  # a head
    ctx.memory_seq_cp(9, 0, -1, -1)
    write(0, 10, 5, 0.0)
    write(0, 15, 5, 0.0)
    write(0, 20, 4, RESIDENT)
    assert cells.runs(0, 24) == [LeanRun(10, 1.0), LeanRun(10, 0.0), LeanRun(4, RESIDENT)]  # fmt: skip
    assert cells.runs(0, 12) == [LeanRun(10, 1.0), LeanRun(2, 0.0)]
    assert cells.runs(9, 10) == [LeanRun(10, 1.0)]
    ctx.memory_seq_rm(0, 12, -1)
    write(0, 12, 2, 0.5)
    assert cells.runs(0, 14) == [LeanRun(10, 1.0), LeanRun(2, 0.0), LeanRun(2, 0.5)]
    # a window: the middle goes, the tail moves up
    ctx.memory_seq_rm(0, 4, 11)
    ctx.memory_seq_add(0, 11, 14, -7)
    assert cells.runs(0, 7) == [LeanRun(4, 1.0), LeanRun(1, 0.0), LeanRun(2, 0.5)]
    # a tail copied behind another front (the head splice)
    write(5, 0, 4, 2.0)
    ctx.memory_seq_cp(0, 5, 4, -1)
    assert cells.runs(5, 7) == [LeanRun(4, 2.0), LeanRun(1, 0.0), LeanRun(2, 0.5)]
    ctx.memory_seq_keep(5)
    assert cells.runs(0, 7) == [LeanRun(7, None)]
    ctx.memory_clear(True)
    assert cells.runs(5, 7) == [LeanRun(7, None)]


def test_what_did_not_happen_is_not_written_down():
    ctx, cells, write = ledger()
    write(0, 0, 6, 1.0)
    ctx.refuse = True
    ctx.memory_seq_rm(0, 2, -1)  # a recurrent cache refuses the cut
    assert cells.runs(0, 6) == [LeanRun(6, 1.0)]
    batch = Rows()
    batch.add_token(0, 6, [0], False)
    ctx.decode_script = [1]  # no room: nothing was written
    assert ctx.decode(batch) == 1
    assert cells.runs(0, 7) == [LeanRun(6, 1.0), LeanRun(1, None)]
    # an image decoded past these calls: positions in the middle nobody wrote
    write(0, 9, 1, 1.0)
    assert cells.runs(0, 10) == [LeanRun(6, 1.0), LeanRun(3, None), LeanRun(1, 1.0)]


def test_a_new_context_starts_empty():
    _, cells, write = ledger()
    write(0, 0, 3, 1.0)
    cells.attach(Cells())
    assert cells.runs(0, 3) == [LeanRun(3, None)]


# ── a session that spans leans: seen in the record and in health ─────────────


def test_the_record_and_health_say_which_leans_a_context_holds(tmp_path):
    from inference.token_record import Always, TokenRecordStore, read_record

    import numpy as np

    eng, lean, ctx = lean_engine({"one": writes(2), "two": writes(3)})
    ctx.logits_ith = lambda i: np.zeros(EOG + 1, np.float32)
    store = TokenRecordStore(
        tmp_path / "token_records",
        always=[Always("end_of_turn", "<end>", 1)],
        piece_of=lambda t: b"x",
        model={"name": "fake", "moe_stream_lean": 0.5},
        strict=True,
    )
    eng.options.token_records = store
    head = Rows()
    for p in (0, 1):
        head.add_token(1, p, [0], False)
    ctx.decode(head)  # the seat's head, at the config's lean
    try:
        seat = eng._seats[0] if eng._seats else make_slot(0)
        eng._seats[:] = [seat]
        seat.n_tokens, seat.static_len, seat.input_ids = 2, 2, [1, 2]
        headers = []
        for rid, at in (("one", RESIDENT), ("two", 0.0)):
            req = make_request(rid, [100, 101, 102], slot=seat)
            req.lean = at
            req.out = FakeBridge()
            loop(eng, [req])
            assert eng.lean_health()["seats"][0]["generating_at"] == at
            run_out(eng)
            store.drain()
            headers.append(read_record(seat._last_token_record.path).header)
    finally:
        store.stop()
    one, two = headers
    assert one["lean"] == "resident"
    assert one["cached_leans"] == [{"tokens": 2, "lean": 0.5}]
    assert two["lean"] == 0.0
    # the head, then the first turn: its 3 prompt tokens and the 2 it fed back
    assert two["cached_leans"] == [{"tokens": 2, "lean": 0.5}, {"tokens": 5, "lean": "resident"}]  # fmt: skip
    assert sum(r["tokens"] for r in two["cached_leans"]) == two["prompt"]["cached"]
    said = eng.lean_health()
    assert said["seats"][0]["cells"][:2] == [LeanRun(2, 0.5), LeanRun(5, RESIDENT)]
    assert said["seats"][0]["generating_at"] is None
    assert (said["now"], said["config"], said["maximum"]) == (0.0, 0.5, RESIDENT)
    assert said["loads"] == 12 and said["favours_member"] is True


def test_a_record_of_a_model_that_is_not_streamed_says_no_lean(tmp_path):
    from inference.token_record import TokenRecordStore

    store = TokenRecordStore(tmp_path / "t", always=[], piece_of=lambda t: b"x", model={})  # fmt: skip
    kept = store.open(request_id="r", stream_id="s", cached_ids=[1], cached=1, head=1,
                      prompt_ids=[2], max_tokens=4, sampler={})  # fmt: skip
    store.stop()
    assert kept.header["lean"] is None and kept.header["cached_leans"] is None


# ── what is refused ──────────────────────────────────────────────────────────


def test_a_request_is_served_what_the_config_allows_or_refused_by_name():
    lean = RoutingLean("mimo", Loader(), 0.5, 1.0, True)
    assert [lean.resolve(a) for a in (None, 0.0, 0.5, 1.0)] == [0.5, 0.0, 0.5, 1.0]
    for above in (1.5, RESIDENT):
        with pytest.raises(LeanRefused, match="moe_stream_lean_max 1.0") as e:
            lean.resolve(above)
        assert e.value.extensions["code"] == LEAN_REFUSED
    assert RoutingLean("mimo", Loader(), None, RESIDENT, True).resolve(RESIDENT) == RESIDENT  # fmt: skip
    # nothing stated in the config: its own lean alone, asked for or not
    fixed = RoutingLean("mimo", Loader(), None, None, False)
    assert fixed.resolve(None) == fixed.resolve(0.0) == 0.0
    with pytest.raises(LeanRefused, match="moe_stream_lean_max states.*lacks it"):
        fixed.resolve(0.5)


class Bundle:
    def __init__(self, *caps):
        self.caps = caps

    def has(self, cap):
        return cap in self.caps


def test_an_older_bundle_is_refused_at_boot_by_the_key_that_needs_it():
    from ouro_llama import UnsupportedOption

    for lean, most, key in (
        (0.5, 1.0, "moe_stream_lean_max 1.0"),
        (None, RESIDENT, "moe_stream_lean_max resident"),
        (RESIDENT, None, "moe_stream_lean resident"),
    ):
        said = key + " needs a bundle.*capability moe_stream_lean"
        with pytest.raises(UnsupportedOption, match=said):
            refuse_a_bundle_that_cannot("m", lean, most, Bundle("moe_stream"))
        refuse_a_bundle_that_cannot("m", lean, most, Bundle("moe_stream_lean"))
    refuse_a_bundle_that_cannot("m", 0.5, None, Bundle())  # as every config until now


@pytest.mark.parametrize(
    "model, why",
    [
        ({"moe_stream_lean_max": 1}, "needs moe_stream"),
        ({"moe_stream": True, "moe_stream_lean": 1, "moe_stream_lean_max": 0.5}, "above model.moe_stream_lean_max 0.5"),
        ({"moe_stream": True, "moe_stream_lean": "resident", "moe_stream_lean_max": 4}, "lean resident is above"),
        ({"moe_stream": True, "moe_stream_lean_max": -1}, "0 or more"),
        ({"moe_stream": True, "moe_stream_lean": "0.5"}, "number of logits"),
    ],
)  # fmt: skip
def test_a_config_whose_range_cannot_be_served_does_not_load(model, why):
    with pytest.raises(ValueError, match=why):
        make_config(model_extra=model)


def test_a_config_states_its_range():
    m = make_config(
        model_extra={"moe_stream": True, "moe_stream_lean_max": "resident"}
    ).model
    assert (m.moe_stream_lean, m.moe_stream_lean_max) == (None, RESIDENT)
    assert C.ModelConfig.model_fields["moe_stream_lean_max"].default is None


# ── the backend: the load, the request ───────────────────────────────────────


def lean_backend(monkeypatch, model_extra, caps):
    from inference import llama_compat
    from inference.backends.llama_cpp_backend import LlamaCppBackend

    monkeypatch.setattr(llama_compat.ouro_module().loaded(), "caps", set(caps))
    return LlamaCppBackend(make_config(model_extra=model_extra))


def test_a_config_with_a_range_does_not_load_on_an_older_bundle(monkeypatch):
    from inference import llama_compat
    from ouro_llama import UnsupportedOption

    monkeypatch.setattr(llama_compat, "llama_class", lambda: pytest.fail("a load"))
    be = lean_backend(monkeypatch, {"moe_stream": True, "moe_stream_lean_max": 1}, ())
    with pytest.raises(UnsupportedOption, match="moe_stream_lean_max"):
        be._create_primary_instance()


def test_the_backend_follows_the_context_it_loaded_and_the_one_it_rebuilds(monkeypatch):
    from types import SimpleNamespace

    be = lean_backend(
        monkeypatch,
        {"moe_stream": True, "moe_stream_lean": 1, "moe_stream_lean_max": 2},
        ("moe_stream_lean",),
    )
    loader = Loader(1.0)
    primary = SimpleNamespace(_model=loader, _ctx=LeanCtx())
    primary._ctx.loader = loader
    lean = be._make_routing_lean(primary)
    assert (lean.config, lean.maximum, lean.now) == (1.0, 2.0, 1.0) and lean.can_change
    b = Rows()
    b.add_token(1, 0, [0], False)
    primary._ctx.decode(b)
    assert lean.cells.runs(0, 1) == [LeanRun(1, 1.0)]

    be._primary_instance, be._routing_lean = primary, lean
    lean.use(0.0)

    def rebuild():
        primary._ctx = LeanCtx()
        primary._ctx.loader = loader

    primary.rebuild_context = rebuild
    pinned_at = []

    def pin():
        pinned_at.append(loader.lean)
        return {}, {}

    monkeypatch.setattr(be, "_pin_batched_heads", pin)
    monkeypatch.setattr(be, "_demote_batched_snapshots", lambda: None)
    be._rebuild_batched_context()
    assert pinned_at == [1.0], "a head pinned again is the config's lean's"
    assert lean.cells.runs(0, 1) == [LeanRun(1, None)], "the new context is empty"
    primary._ctx.decode(b)
    assert lean.cells.runs(0, 1) == [LeanRun(1, 1.0)]

    be = lean_backend(monkeypatch, {}, ())
    assert be._make_routing_lean(primary) is None


@pytest.mark.parametrize("asked, served", [(None, 0.5), (0.0, 0.0), (RESIDENT, None)])
def test_a_generation_is_submitted_at_the_lean_it_is_served(asked, served):
    from inference.generate_options import GenerateOptions

    be = seat_backend()
    be._routing_lean = RoutingLean("m", Loader(0.5), 0.5, 1.0, True)
    seen = []

    class Engine:
        def submit(self, req):
            seen.append(req.lean)
            req.out.finish()
            return "s"

        def cancel(self, sid):
            pass

    be._engine = Engine()

    async def run():
        async for _ in be._batched_stream(
            make_slot(0), [1, 2, 3], 8, 0.0, GenerateOptions(lean=asked)
        ):
            pass

    if served is None:
        with pytest.raises(LeanRefused):
            asyncio.run(run())
        assert not seen
    else:
        asyncio.run(run())
        assert seen == [served]


def test_a_model_that_is_not_streamed_serves_any_lean_as_none():
    from inference.generate_options import GenerateOptions

    be = seat_backend()
    seen = []

    class Engine:
        def submit(self, req):
            seen.append(req.lean)
            req.out.finish()
            return "s"

        def cancel(self, sid):
            pass

    be._engine = Engine()

    async def run():
        async for _ in be._batched_stream(
            make_slot(0), [1, 2, 3], 8, 0.0, GenerateOptions(lean=0.0)
        ):
            pass

    asyncio.run(run())
    assert seen == [None]


# ── the wire ─────────────────────────────────────────────────────────────────


def _gql(monkeypatch):
    import api.graphql_api as gql
    from core import inference as ci

    seen = {}

    async def whole(**kw):
        seen["completion"] = kw["lean"]
        return ci.CompletionOutcome(text="x", tokens_generated=1, lean=kw["lean"])

    async def raw(**kw):
        seen["raw"] = kw["lean"]
        return "x", 1, None, kw["lean"]

    async def vision(**kw):
        seen["vision"] = kw["lean"]
        return ci.VisionOutcome(text="x", lean=kw["lean"])

    def stream(name):
        async def chunks(**kw):
            seen[name] = kw["lean"]
            yield "x", False
            yield "", True

        return chunks

    class Manager:
        async def session_turn_complete(self, **kw):
            seen["session"] = kw["lean"]
            return "x", 1, {"lean": kw["lean"]}

        async def session_turn(self, **kw):
            seen["session stream"] = kw["lean"]
            yield "x"

        def last_token_record(self, sid):
            return None

        def last_lean(self, sid):
            return RESIDENT

    monkeypatch.setattr(gql, "run_completion", whole)
    monkeypatch.setattr(gql, "run_tool_completion", whole)
    monkeypatch.setattr(gql, "run_raw_completion", raw)
    monkeypatch.setattr(ci, "run_vision_completion", vision)
    monkeypatch.setattr(gql, "stream_completion", stream("stream"))
    monkeypatch.setattr(gql, "stream_tool_completion", stream("tool stream"))
    monkeypatch.setattr(gql, "_get_session_manager", lambda: Manager())
    return gql, seen


@pytest.mark.parametrize("said, is_", [("0", 0.0), ("0.5", 0.5), ('"resident"', RESIDENT), ("null", None)])  # fmt: skip
def test_every_query_that_generates_takes_a_lean_and_says_the_one_served(monkeypatch, said, is_):  # fmt: skip
    gql, seen = _gql(monkeypatch)
    out = None if is_ is None else lean_word(is_)
    req = '{prompt: "p", lean: ' + said + "}"
    turn = '{sessionId: "s", prompt: "p", lean: ' + said + "}"
    seen_in = '{prompt: "p", images: [], lean: ' + said + "}"
    for name, op in (
        ("completion", "{ completion(request: %s) { lean } }"),
        ("completion", "{ completion(request: %s, useTools: true) { lean } }"),
        ("raw", "{ rawCompletion(request: %s) { lean } }"),
        ("session", "{ sessionCompletion(request: %s) { lean } }"),
        ("completion", "mutation { createCompletion(request: %s) { lean } }"),
        ("vision", "mutation { visionCompletion(request: %s) { lean } }"),
    ):
        text = op % {"session": turn, "vision": seen_in}.get(name, req)
        seen.clear()
        r = asyncio.run(gql.schema.execute(text))
        assert r.errors is None, (text, r.errors)
        assert seen == {name: is_} and list(r.data.values()) == [{"lean": out}], text

    async def last(text):
        chunks = [c async for c in await gql.schema.subscribe(text)]
        assert all(c.errors is None for c in chunks), chunks
        return list(chunks[-1].data.values())[0]["lean"]

    seen.clear()
    asked = "subscription { %s(request: %s) { lean } }"
    assert asyncio.run(last(asked % ("sessionTurn", turn))) == "resident"
    asyncio.run(last(asked % ("streamCompletion", req)))
    asyncio.run(last(asked.replace(")", ", useTools: true)") % ("streamCompletion", req)))  # fmt: skip
    assert seen == {"session stream": is_, "stream": is_, "tool stream": is_}


@pytest.mark.parametrize("bad", ["-1", '"0.5"', "true"])
def test_what_is_no_lean_never_reaches_a_model(monkeypatch, bad):
    gql, seen = _gql(monkeypatch)
    q = """query Q($l: RoutingLean) {
             completion(request: {prompt: "p", lean: $l}) { lean } }"""
    r = asyncio.run(gql.schema.execute(q, variable_values={"l": json.loads(bad)}))
    assert r.errors and "routing lean" in str(r.errors[0]) and not seen


def test_health_says_the_lean_and_what_the_cells_hold(monkeypatch):
    import api.graphql_api as gql

    block = {
        "now": 0.0, "config": 0.5, "maximum": RESIDENT, "changes": 3, "waiting": 1, "loads": 12, "favours_member": None,
        "seats": [{"seat": 0, "generating_at": 0.0, "cells": [LeanRun(5, 0.5), LeanRun(2, None)]}],
        "heads": [{"name": "default", "cells": [LeanRun(5, 0.5)]}],
    }  # fmt: skip
    status = {"status": "ok", "pool_size": 1, "available_instances": 1, "in_flight": 0}

    def health():
        return {**status, "routing_lean": block}

    monkeypatch.setattr(gql, "get_health_status", health)
    q = """{ health { routingLean { now config maximum changes waiting loads favoursMember
             seats { seat generatingAt cells { tokens lean } } heads { name cells { tokens lean } } } } }"""
    r = asyncio.run(gql.schema.execute(q))
    assert r.errors is None, r.errors
    assert r.data["health"]["routingLean"] == {
        "now": 0.0, "config": 0.5, "maximum": "resident", "changes": 3, "waiting": 1, "loads": 12, "favoursMember": None,
        "seats": [{"seat": 0, "generatingAt": 0.0, "cells": [{"tokens": 5, "lean": 0.5}, {"tokens": 2, "lean": None}]}],
        "heads": [{"name": "default", "cells": [{"tokens": 5, "lean": 0.5}]}],
    }  # fmt: skip


# ── between the wire and the backend ─────────────────────────────────────────


def test_a_session_turn_hands_its_lean_to_the_backend(monkeypatch):
    import core.session_manager as sm
    from conftest import Rig

    rig = Rig("harmony", resident=True)
    monkeypatch.setattr(sm, "get_cached_tokenizer", lambda: rig.tok)
    seen = []
    generate = rig.backend.generate_stream_async

    def spied(**kw):
        seen.append(kw["options"].lean)
        return generate(**kw)

    rig.backend.generate_stream_async = spied
    sid = rig.start()
    text = "<|channel|>final<|message|>ok"
    for lean in (0.0, None):
        rig.scripts.append(text)
        asyncio.run(rig.mgr.session_turn_complete(sid, "q", 64, 0.7, lean=lean))
    assert seen == [0.0, None]


# ── the binding ──────────────────────────────────────────────────────────────


def test_the_binding_sets_and_reads_a_lean(monkeypatch):
    from types import SimpleNamespace

    from ouro_llama import _lib, core

    calls = []

    def set_lean(h, lean):
        calls.append((h, lean))
        return lean >= 0

    lib = SimpleNamespace(
        ouro_moe_stream_set_lean=set_lean,
        ouro_moe_stream_counters=lambda h: b'{"route_lean": "resident", "misses": 3}',
    )
    model = core.Model.__new__(core.Model)
    model.lib, model.h = lib, 7
    model.moe_stream_set_lean(RESIDENT)
    with pytest.raises(ValueError, match="does not take a routing lean"):
        model.moe_stream_set_lean(-1.0)
    assert calls == [(7, math.inf), (7, -1.0)]
    assert model.moe_stream_counters() == {"route_lean": "resident", "misses": 3}
    model.h = None
    assert set(_lib.CAP_SIGNATURES["moe_stream_lean"]) == {
        "ouro_moe_stream_set_lean",
        "ouro_moe_stream_counters",
    }
