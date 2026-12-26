"""Batched-vision install: the multimodal prefix machinery.

Pins the contracts probe_vision_kv_integrity.py proved on hardware
(2026-08-26, dev/BATCHED_VISION_2026-08-26.md): text and image rows land
on the SEAT's seq at sequential positions with no logits requested;
image rows appear in slot.input_ids only as the negative MEDIA_SENTINEL
(never a real id — a sentinel that reaches detokenize or a replay must
fail loudly, not decode as garbage); has_media marks the seat
non-snapshottable; prepare_seat clears the mark and serves the synthetic
EMPTY vision persona head without touching any band seq; and the install
orchestrator enforces the position law for atomic (M-RoPE-class)
installs instead of silently corrupting occupancy.
"""

from __future__ import annotations

import asyncio
import base64
from concurrent.futures import Future

import pytest

from core.config import GenerationConfig
from inference.batched_engine import BatchedEngine, PersonaHead, SeqSlot
from inference.vision_batched import (
    MediaChunk,
    SplitPrompt,
    VisionInstallError,
    install_multimodal_prefix,
)
from conftest import (
    engine_options,
    FakeCtx,
    batched_vision_rig,
    engine_with as _engine_with,
)


def _no_refusal() -> BaseException:
    """The pool's refusal for a test that never closes it."""
    return AssertionError("a lease was refused: the pool closed")


def _mk_engine(decode_script=None):
    ctx = FakeCtx(decode_script=decode_script or [0] * 64)
    eng = _engine_with(ctx, samplers={}, n_batch=8, seats=2)
    return eng, ctx


def _bare_slot(seq=0):
    s = SeqSlot(seq=seq, _n_ctx=4096)
    s.n_tokens = 0
    s.input_ids = []
    return s


# ── eval_tokens_on_slot ──────────────────────────────────────────────


def test_text_install_rows_positions_and_chunking():
    eng, ctx = _mk_engine()
    slot = _bare_slot(seq=1)
    toks = list(range(100, 119))  # 19 tokens at n_batch 8 -> 3 decodes
    eng.eval_tokens_on_slot(slot, toks)
    assert slot.n_tokens == 19
    assert slot.input_ids == toks
    assert slot.has_media is False
    assert len(ctx.decoded_batches) == 3
    flat = [r for b in ctx.decoded_batches for r in b]
    assert [r[0] for r in flat] == toks
    assert [r[1] for r in flat] == list(range(19))  # sequential positions
    assert all(r[2] == (1,) for r in flat)  # the SEAT's seq
    assert not any(r[3] for r in flat)  # no logits during install


def test_text_install_decode_failure_raises_and_stops():
    eng, ctx = _mk_engine(decode_script=[0, 2])
    slot = _bare_slot()
    with pytest.raises(RuntimeError, match="text decode ret=2"):
        eng.eval_tokens_on_slot(slot, list(range(16)))
    # the first sub-batch landed; the second did not book anything
    assert slot.n_tokens == 8
    assert len(slot.input_ids) == 8


# ── eval_embd_on_slot ────────────────────────────────────────────────


def test_embd_install_sentinels_and_media_mark():
    np = pytest.importorskip("numpy")
    eng, ctx = _mk_engine()
    slot = _bare_slot(seq=1)
    slot.n_tokens = 5  # text1 already installed
    slot.input_ids = [9] * 5
    n_embd, n_rows = 16, 11  # 11 rows at n_batch 8 -> 2 sub-batches
    embd = np.arange(n_rows * n_embd, dtype=np.float32)
    eng.eval_embd_on_slot(slot, embd, n_rows, n_embd)
    assert slot.n_tokens == 16
    assert slot.input_ids[:5] == [9] * 5
    assert slot.input_ids[5:] == [BatchedEngine.MEDIA_SENTINEL] * n_rows
    assert all(t < 0 for t in slot.input_ids[5:])  # never a real vocab id
    assert slot.has_media is True
    # the binding's batch holds the LAST sub-batch: 3 rows at pos 13..15
    # (ouro's add_embeddings call; until 2026-12-11 the fork's LlamaBatch)
    rows, pos, seqs, logits = eng._embd_batch.embeddings
    assert len(rows) == 3 and eng._embd_batch.n_tokens() == 3
    assert pos == [13, 14, 15]
    assert seqs == [1]
    assert logits == [False, False, False]


# ── prepare_seat interplay ───────────────────────────────────────────


def test_prepare_seat_clears_media_and_serves_empty_vision_head():
    eng, ctx = _mk_engine()
    eng._persona_heads["vision"] = PersonaHead(name="vision", seq=-1, tokens=[])
    slot = _bare_slot(seq=0)
    slot.has_media = True
    slot.input_ids = [BatchedEngine.MEDIA_SENTINEL] * 4
    slot.n_tokens = 4
    eng.prepare_seat(slot, "vision")
    assert slot.has_media is False
    assert slot.n_tokens == 0 and slot.input_ids == []
    # the empty head must never memory_seq_cp from its (fake) seq -1
    assert not any(src == -1 for src, *_ in ctx.seq_cp_calls)


# ── install orchestrator ─────────────────────────────────────────────


class _InlineEngine:
    """control() executes the fn inline and returns a done Future —
    the decode-thread contract without the thread. The atomic image install
    and the seat scrub are the REAL engine's (its bookkeeping is under test)."""

    MEDIA_SENTINEL = BatchedEngine.MEDIA_SENTINEL

    class _MemCtx:
        """Just enough context for an install: each seq's KV end (-1: empty)."""

        def __init__(self):
            self.end = {}

        def memory_seq_pos_max(self, seq):
            return self.end.get(seq, -1)

        def memory_seq_rm(self, seq, p0, p1):
            if p0 <= 0 and p1 < 0:
                self.end.pop(seq, None)
            return True

    eval_image_on_slot = BatchedEngine.eval_image_on_slot
    _idle_lean = BatchedEngine._idle_lean
    options = engine_options()
    empty_seat = BatchedEngine.empty_seat
    _seat_rm = BatchedEngine._seat_rm
    _drop_checkpoint = BatchedEngine._drop_checkpoint

    def __init__(self):
        self.ops = []
        self._llama = type("L", (), {})()
        self._llama._ctx = self._MemCtx()
        self._seats, self._copied_seqs, self._ring_cut_seqs = [], set(), set()

    def control(self, fn):
        fut: Future = Future()
        try:
            self.ops.append(fn)
            fut.set_result(fn())
        except Exception as exc:  # noqa: BLE001 — mirror engine behaviour
            fut.set_exception(exc)
        return fut

    def _wrote(self, slot):
        end = getattr(self._llama._ctx, "end", None)
        if end is not None:
            end[slot.seq] = slot.n_tokens - 1

    def eval_tokens_on_slot(self, slot, tokens):
        slot.input_ids.extend(tokens)
        slot.n_tokens += len(tokens)
        self._wrote(slot)

    def eval_embd_on_slot(self, slot, embd, n_rows, n_embd):
        slot.input_ids.extend([self.MEDIA_SENTINEL] * n_rows)
        slot.n_tokens += n_rows
        slot.has_media = True
        self._wrote(slot)


class _FakeEncoder:
    """``atomic_delta``: the positions an atomic image takes (None: one per
    cell). ``mrope``: its cells all sit at its first position (M-RoPE), so the
    KV ends there; else they sit one a position."""

    def __init__(self, atomic_delta=None, mrope=False):
        self.encoded = []
        self.atomic_delta = atomic_delta
        self.mrope = mrope

    def encode(self, chunk, n_embd_inp):
        self.encoded.append(chunk)
        return b"embd"  # opaque; inline engine ignores it

    def decode_image_atomic(self, lctx, chunk, embd, n_past, seq_id, n_batch):
        delta = self.atomic_delta if self.atomic_delta is not None else chunk.n_tokens
        if hasattr(lctx, "end") and delta > 0:
            lctx.end[seq_id] = n_past if self.mrope else n_past + delta - 1
        return n_past + delta


def _chunk(n_tokens, atomic=False):
    ch = MediaChunk(ptr=object(), n_tokens=n_tokens, needs_atomic=atomic)
    ch._freed = True  # no real C pointer to free
    return ch


def test_install_orchestrates_text_then_embd_then_position():
    eng = _InlineEngine()
    slot = _bare_slot(seq=1)
    split = SplitPrompt(pre=[[5, 6, 7], _chunk(10), [8, 9]], text2=[1])
    asyncio.run(install_multimodal_prefix(eng, _FakeEncoder(), slot, split, 16, 8))
    assert slot.n_tokens == 15
    assert slot.input_ids[:3] == [5, 6, 7]
    assert slot.input_ids[3:13] == [BatchedEngine.MEDIA_SENTINEL] * 10
    assert slot.input_ids[13:] == [8, 9]
    assert slot.has_media is True


def test_atomic_install_books_mrope_divergence_as_cell_debt():
    """An M-RoPE install whose n_past advance diverges from the cell count
    (paddle: a page is 1,240 cells moving n_past by 40) must keep
    input_ids POSITION-dense — exactly `delta` sentinels — and book the
    remaining cells as cell_debt so occupancy sees the physical cache.
    The original refusal here was the 2026-08-29 recheck's finding: the
    guard was the ONLY thing keeping paddle off the batched path."""
    eng = _InlineEngine()
    slot = _bare_slot(seq=1)
    split = SplitPrompt(pre=[_chunk(10, atomic=True)], text2=[1])
    asyncio.run(
        install_multimodal_prefix(
            eng, _FakeEncoder(atomic_delta=7, mrope=True), slot, split, 16, 8
        )
    )
    assert slot.n_tokens == 7, "position authority is new_n_past"
    assert slot.input_ids == [BatchedEngine.MEDIA_SENTINEL] * 7
    assert slot.cell_debt == 3, "10 cells - 7 positions"
    assert slot.has_media is True


def test_atomic_install_muse_shape_is_byte_identical_to_before():
    """delta == n_tokens (every 1-pos-per-token family, muse included)
    must produce EXACTLY the pre-cell-debt state: n_tokens sentinels,
    zero debt. One code path; the figtext campaign's behaviour is the
    regression fence."""
    eng = _InlineEngine()
    slot = _bare_slot(seq=1)
    split = SplitPrompt(pre=[_chunk(10, atomic=True)], text2=[1])
    asyncio.run(install_multimodal_prefix(eng, _FakeEncoder(), slot, split, 16, 8))
    assert slot.n_tokens == 10
    assert slot.input_ids == [BatchedEngine.MEDIA_SENTINEL] * 10
    assert slot.cell_debt == 0
    assert slot.has_media is True


def test_an_atomic_install_keeps_the_drafter_covered():
    """An atomic image decode runs past the drafter's decode hook; without
    the bridge the seat's rows above the image are uncovered and it decodes
    plainly (speed only, which nothing else would notice)."""
    eng = _InlineEngine()
    bridged = []
    eng._llama._ctx._dflash = type(
        "D", (), {"bridge": lambda self, seq, a, b: bridged.append((seq, a, b))}
    )()
    slot = _bare_slot(seq=3)
    split = SplitPrompt(pre=[_chunk(10, atomic=True)], text2=[1])
    asyncio.run(
        install_multimodal_prefix(
            eng, _FakeEncoder(atomic_delta=7, mrope=True), slot, split, 16, 8
        )
    )
    assert bridged == [(3, 0, 7)]


def test_atomic_install_still_refuses_impossible_position_advances():
    """delta <= 0 or delta > n_tokens is not a divergence, it is
    corruption — the install must fail (the request's error since 2026-12-21;
    a fallback to the private path before), never book it."""
    eng = _InlineEngine()
    slot = _bare_slot(seq=1)
    split = SplitPrompt(pre=[_chunk(10, atomic=True)], text2=[1])
    with pytest.raises(VisionInstallError, match="position law"):
        asyncio.run(
            install_multimodal_prefix(
                eng, _FakeEncoder(atomic_delta=0), slot, split, 16, 8
            )
        )
    eng2 = _InlineEngine()
    slot2 = _bare_slot(seq=1)
    split2 = SplitPrompt(pre=[_chunk(10, atomic=True)], text2=[1])
    with pytest.raises(VisionInstallError, match="position law"):
        asyncio.run(
            install_multimodal_prefix(
                eng2, _FakeEncoder(atomic_delta=11), slot2, split2, 16, 8
            )
        )


# ── run_vision_completion: a batched failure is the request's (P2) ──────


@pytest.mark.asyncio
async def test_a_batched_failure_is_the_requests_error(monkeypatch):
    """Since 2026-12-21 nothing comes after the batched path: an install that
    fails is the request's error, as itself. Until then a None from the
    batched helper fell through to the private path, which then served the
    request or failed with its own error."""
    from core import inference as ci

    seen = {"batched": 0}

    async def _fails(*a, **k):
        seen["batched"] += 1
        raise VisionInstallError("embd decode failed")

    monkeypatch.setattr(ci, "_run_vision_batched", _fails)
    assert not hasattr(ci, "_run_vision_private"), "the private path went"

    class _Cfg:
        mmproj_path = "/nonexistent/mmproj.gguf"
        family = "muse-glimmer"
        name = "test"
        vision_image_roots = []
        vision_max_image_bytes = 1024

    _gen = GenerationConfig.model_construct(
        max_tokens_default=32, temperature_default=0.0
    )

    class _Backend:
        config = type("C", (), {"model": _Cfg(), "generation": _gen})()
        vision_paths_served: set = set()

    backend = _Backend()

    async def _gb(model=None):
        return backend

    monkeypatch.setattr(ci, "_get_backend", _gb)
    uri = "data:image/png;base64," + base64.b64encode(b"png?").decode()
    with pytest.raises(VisionInstallError, match="embd decode failed"):
        await ci.run_vision_completion(
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "x"},
                        {"type": "image_url", "image_url": {"url": uri}},
                    ],
                }
            ]
        )
    assert seen == {"batched": 1}
    assert backend.vision_paths_served == set(), "nothing was served"


@pytest.mark.asyncio
async def test_a_model_whose_engine_is_not_up_is_told_to_retry(monkeypatch):
    """No engine yet (a backend still warming): the request is refused as
    retriable, before any seat or encoder is touched. Until 2026-12-21 the
    batched helper returned None and the private path served it."""
    from core import inference as ci
    from core.errors import RetryShortly

    async def _generate(**kw):  # pragma: no cover — must not be reached
        raise AssertionError("generated without an engine")

    rig = batched_vision_rig(monkeypatch, _generate)
    rig.backend._engine = None
    with pytest.raises(RetryShortly, match="batched engine is not up"):
        await ci._run_vision_batched(
            rig.backend, rig.mcfg, rig.msgs, None, [], 100, 0.0
        )
    assert rig.calls == []


@pytest.mark.asyncio
async def test_an_encoder_pool_that_cannot_load_fails_the_request(monkeypatch):
    """The projector copies do not load (a missing file, no room on the
    device): the request fails with that error, counted, before any seat is
    taken. (The private path's own test of this went with it, 2026-12-21.)"""
    from core import inference as ci

    async def _generate(**kw):  # pragma: no cover — must not be reached
        raise AssertionError("generated without an encoder")

    rig = batched_vision_rig(monkeypatch, _generate)

    async def _unloadable():
        raise VisionInstallError("mtmd_init_from_file failed for mmproj.gguf")

    rig.backend.vision_encoders = _unloadable
    with pytest.raises(VisionInstallError, match="mtmd_init_from_file failed"):
        await ci._run_vision_batched(
            rig.backend, rig.mcfg, rig.msgs, None, [], 100, 0.0
        )
    assert rig.backend._vision_batched_stats["failed"] == 1
    assert rig.calls == []


def test_install_preflight_scrubs_disagreeing_kv():
    """The 2026-08-26 19:15 race: a seq holding stale KV while the slot
    reads empty must be scrubbed BEFORE row one, never decoded onto."""
    eng = _InlineEngine()
    scrubbed = {"n": 0}

    class _DirtyCtx(_InlineEngine._MemCtx):
        def memory_seq_pos_max(self, seq):
            return 2783 if scrubbed["n"] == 0 else -1

        def memory_seq_rm(self, seq, p0, p1):
            scrubbed["n"] += 1
            return True

    eng._llama._ctx = _DirtyCtx()
    slot = _bare_slot(seq=4)
    split = SplitPrompt(pre=[[5, 6], _chunk(3)], text2=[1])
    asyncio.run(install_multimodal_prefix(eng, _FakeEncoder(), slot, split, 16, 8))
    assert scrubbed["n"] == 1  # stale KV removed before any install row
    assert slot.n_tokens == 5  # 2 text + 3 media, from a clean base


# ── encoder pool (per-stream encode, 2026-08-29) ─────────────────────


@pytest.mark.asyncio
async def test_encoder_pool_leases_are_parallel_and_disjoint(monkeypatch):
    """At size 2, two concurrent leases hold DIFFERENT members — the whole
    point of the pool: encode was the serial 38% of a crop request."""
    from inference.vision_batched import MtmdEncoder, MtmdEncoderPool

    monkeypatch.setattr(MtmdEncoder, "ensure", lambda self, m: None)
    pool = MtmdEncoderPool(mmproj_path="/fake.gguf", size=2, refuse=_no_refusal)
    await pool.ensure(object())
    async with pool.lease() as a:
        async with pool.lease() as b:
            assert a is not b


@pytest.mark.asyncio
async def test_encoder_pool_size_one_serializes(monkeypatch):
    """size=1 must behave like the old single encoder: a second lease
    waits until the first releases."""
    import asyncio

    from inference.vision_batched import MtmdEncoder, MtmdEncoderPool

    monkeypatch.setattr(MtmdEncoder, "ensure", lambda self, m: None)
    pool = MtmdEncoderPool(mmproj_path="/fake.gguf", size=1, refuse=_no_refusal)
    await pool.ensure(object())
    order: list[str] = []

    async def first():
        async with pool.lease():
            order.append("first-in")
            await asyncio.sleep(0.02)
            order.append("first-out")

    async def second():
        await asyncio.sleep(0.005)  # start after `first` holds the lease
        async with pool.lease():
            order.append("second-in")

    await asyncio.gather(first(), second())
    assert order == ["first-in", "first-out", "second-in"]


@pytest.mark.asyncio
async def test_encoder_pool_releases_on_exception(monkeypatch):
    """A leaked lease silently shrinks the pool until vision deadlocks (the
    failure shape the private path's context checkout guarded against, until
    it went on 2026-12-21). Release must survive a raise inside the lease."""
    from inference.vision_batched import MtmdEncoder, MtmdEncoderPool

    monkeypatch.setattr(MtmdEncoder, "ensure", lambda self, m: None)
    pool = MtmdEncoderPool(mmproj_path="/fake.gguf", size=1, refuse=_no_refusal)
    await pool.ensure(object())
    with pytest.raises(RuntimeError):
        async with pool.lease():
            raise RuntimeError("boom")
    async with pool.lease() as enc:  # would hang forever on a leak
        assert enc is not None


@pytest.mark.asyncio
async def test_encoder_pool_ensure_is_idempotent(monkeypatch):
    from inference.vision_batched import MtmdEncoder, MtmdEncoderPool

    calls = {"n": 0}

    def _ensure(self, m):
        calls["n"] += 1

    monkeypatch.setattr(MtmdEncoder, "ensure", _ensure)
    pool = MtmdEncoderPool(mmproj_path="/fake.gguf", size=3, refuse=_no_refusal)
    await pool.ensure(object())
    await pool.ensure(object())
    assert calls["n"] == 3, "each member once, second ensure a no-op"


@pytest.mark.asyncio
async def test_a_degenerate_generation_raises_as_itself(monkeypatch):
    """Live 2026-10-02 (tensor split): a table transcription looped on empty
    cells, the batched helper swallowed the DegenerateGenerationError and
    returned None, and the request failed with the private path's error
    instead (the backend then refused a private context under tensor split).
    The abort is a verdict on the generation: it must surface as itself, not
    as an install failure (it is not counted in ``failed``), and the seat
    must still be scrubbed and released."""
    from core import inference as ci
    from inference.repetition import DegenerateGenerationError

    async def _loop(**kw):
        raise DegenerateGenerationError("cycle period 4 x 12", tokens_generated=557)

    rig = batched_vision_rig(monkeypatch, _loop)
    with pytest.raises(DegenerateGenerationError, match="cycle period 4 x 12"):
        await ci._run_vision_batched(
            rig.backend, rig.mcfg, rig.msgs, None, [], 100, 0.0
        )
    assert rig.calls[-2:] == [("scrub", "vision"), ("release", True)]
    assert rig.backend._vision_batched_stats["failed"] == 0


@pytest.mark.asyncio
async def test_install_and_generation_are_one_guarded_span(monkeypatch):
    """Soak, 2026-12-13 01:23. A proactive refresh drains on the guard's
    count alone ("1 seat(s) out, 0 generation(s) live"), and the batched
    path's install ran outside any guard: the drain read the seat of a vision
    request that sat between its install and its generation as an idle
    session's, and rebuilt the context under it. The image's cells were gone,
    the stream decoded its four tail tokens from position 0 and was aborted
    as a run of one token.

    The request's GPU work is one span, as it was on the private path: the head is
    forked again inside the guard (a rebuild may have run while the request
    waited at the gate with its seat in hand), then the install, then the
    generation, which is told the guard is already held (waiting at the gate
    a second time, with the count up, would hold a drain to its deadline)."""
    from core import inference as ci

    async def _answer(**kw):
        return "a figure"

    rig = batched_vision_rig(monkeypatch, _answer)
    out = await ci._run_vision_batched(
        rig.backend, rig.mcfg, rig.msgs, None, [], 100, 0.0
    )
    assert out is not None and out.text == "a figure"
    assert rig.calls == [
        ("head", "vision"),  # inside the guard, before anything sits above it
        ("install", 1),
        ("generate", 1, True),  # the guard still held, and said to be held
        ("scrub", "vision"),
        ("release", True),
    ]


@pytest.mark.asyncio
async def test_an_explicit_level_returns_the_final_channel_only(monkeypatch):
    """With the thinking channel open, `text` is the content phase -- the
    text path's FSM -- and the reasoning never reaches the caller."""
    from core import inference as ci

    raw = (
        " to=self<|message|>Row 2 sits one column left? No: the header has"
        ' "Sample". Draft {"verdict": "fixed"} -- no, it is fine.<|eom|>'
        "<|start|>assistant to=user<|message|>VERDICT: ok<|eot|>"
    )

    async def _gen(**kw):
        return raw

    monkeypatch.setattr(ci, "_get_delimiter", lambda: "x")
    monkeypatch.setattr(ci, "_get_fsm_family", lambda: "muse-glimmer")
    rig = batched_vision_rig(monkeypatch, _gen)
    out = await ci._run_vision_batched(
        rig.backend, rig.mcfg, rig.msgs, 50, [], 100, 1.0
    )
    assert out.text == "VERDICT: ok"
    assert rig.prompts[-1].endswith("<|start|>assistant")
    # without a level nothing is stripped beyond vision_clean (forced channel)
    rig2 = batched_vision_rig(monkeypatch, _gen)
    out2 = await ci._run_vision_batched(
        rig2.backend, rig2.mcfg, rig2.msgs, None, [], 100, 1.0
    )
    assert rig2.prompts[-1].endswith("to=user<|message|>")
    assert "verdict" in out2.text, "forced path: the stream is taken as the answer"


@pytest.mark.asyncio
async def test_effort_zero_forces_the_channel_and_the_reply_is_not_fsm_split(
    monkeypatch,
):
    """D1 (2026-12-04): the figure and OCR readers ASK for 0. On muse that is
    the forced content channel, and the forced stream must come back as the
    answer: the FSM labels a stream with no channel header all-delimiter, so
    splitting it (what an explicit effort used to trigger) returned ""."""
    from core import inference as ci

    raw = "Figure 3: Raman spectra of calcite, 1086 cm-1 strongest.<|eot|>"

    async def _gen(**kw):
        return raw

    monkeypatch.setattr(ci, "_get_delimiter", lambda: "x")
    monkeypatch.setattr(ci, "_get_fsm_family", lambda: "muse-glimmer")
    rig = batched_vision_rig(monkeypatch, _gen)
    rig.mcfg.default_effort = 75  # a thinking default does not leak into 0
    out = await ci._run_vision_batched(rig.backend, rig.mcfg, rig.msgs, 0, [], 100, 1.0)
    assert rig.prompts[-1].endswith("assistant to=user<|message|>")
    assert out.text == "Figure 3: Raman spectra of calcite, 1086 cm-1 strongest."


@pytest.mark.asyncio
async def test_an_absent_effort_serves_default_effort_and_is_fsm_split(monkeypatch):
    """An absent effort is the serving config's default_effort, as on text:
    muse resting at 10 thinks in its own channel, and `text` is the final
    channel only."""
    from core import inference as ci

    raw = (
        " to=self<|message|>Row 2 sits one column left? No.<|eom|>"
        "<|start|>assistant to=user<|message|>VERDICT: ok<|eot|>"
    )

    async def _gen(**kw):
        return raw

    monkeypatch.setattr(ci, "_get_delimiter", lambda: "x")
    monkeypatch.setattr(ci, "_get_fsm_family", lambda: "muse-glimmer")
    rig = batched_vision_rig(monkeypatch, _gen)
    rig.mcfg.default_effort = 10
    out = await ci._run_vision_batched(
        rig.backend, rig.mcfg, rig.msgs, None, [], 100, 1.0
    )
    assert "Reasoning strength: low" in rig.prompts[-1]
    assert rig.prompts[-1].endswith("<|start|>assistant")
    assert out.text == "VERDICT: ok"


def test_preflight_refuses_a_seat_with_a_live_occupant_instead_of_scrubbing():
    """2026-10-10, the seq-6 incident: on a seat issued twice, the 'stale'
    KV the preflight found was another request's live 18,894-token prompt,
    and the scrub wiped it. A live occupant (stream or queued admission)
    now refuses the install; genuinely stale KV is still scrubbed."""
    from types import SimpleNamespace

    from inference.batched_engine import StreamPhase

    class _BusyCtx:
        def __init__(self):
            self.removed = []

        def memory_seq_pos_max(self, seq):
            return 18893

        def memory_seq_rm(self, seq, p0, p1):
            self.removed.append((seq, p0, p1))
            return True

    eng = _InlineEngine()
    eng._llama._ctx = _BusyCtx()
    slot = _bare_slot(seq=6)
    eng._streams = {
        "0276be18256e": SimpleNamespace(
            slot=slot, phase=StreamPhase.DECODING, stream_id="0276be18256e"
        )
    }
    eng._waiting = []
    split = SplitPrompt(pre=[[5, 6, 7]], text2=[1])
    with pytest.raises(VisionInstallError, match="live occupant"):
        asyncio.run(install_multimodal_prefix(eng, _FakeEncoder(), slot, split, 16, 8))
    assert eng._llama._ctx.removed == []  # the live KV was not touched

    # a queued admission on the seat refuses too
    eng._streams = {}
    eng._waiting = [SimpleNamespace(slot=slot, request_id="q1")]
    with pytest.raises(VisionInstallError):
        asyncio.run(install_multimodal_prefix(eng, _FakeEncoder(), slot, split, 16, 8))

    # no occupant: stale KV is scrubbed as before and the install proceeds
    eng._waiting = []
    asyncio.run(install_multimodal_prefix(eng, _FakeEncoder(), slot, split, 16, 8))
    assert eng._llama._ctx.removed == [(6, 0, -1)]
    assert slot.input_ids[:3] == [5, 6, 7]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [VisionInstallError("embd decode failed"), RuntimeError("unexpected")],
    ids=["install-error", "any-other-error"],
)
async def test_a_failed_install_fails_the_request_with_the_seat_scrubbed(
    monkeypatch, error
):
    """THE CONTRACT since 2026-12-21: a batched install that fails is the
    request's error, as itself and counted (``failed``), and the seat goes
    back scrubbed and released. Until then the request fell back to the
    private path (None) and the fallback was counted."""
    from core import inference as ci
    from inference import vision_batched as vb

    async def _generate(**kw):  # pragma: no cover — must not be reached
        raise AssertionError("generation after a failed install")

    r = batched_vision_rig(monkeypatch, _generate)

    async def _install(*a, **k):
        raise error

    monkeypatch.setattr(vb, "install_multimodal_prefix", _install)
    with pytest.raises(type(error), match=str(error)):
        await ci._run_vision_batched(r.backend, r.mcfg, r.msgs, None, [], 100, 0.0)
    assert r.backend._vision_batched_stats["failed"] == 1
    assert r.backend._vision_batched_stats["served"] == 0
    assert r.calls[-2:] == [("scrub", "vision"), ("release", True)]


# ── the three-way split and mtmd's tokenize step ─────────────────────
# What is installed (everything through the last image) and what the stream
# prefills (the text after it). An off-by-one installs a prefix missing an
# image; a leak on any path is C memory.


class _Freed:
    def __init__(self, log, name):
        self.log, self.name = log, name

    def free(self):
        self.log.append(self.name)


def _media(log, name):
    return MediaChunk(ptr=_Freed(log, name), n_tokens=4, needs_atomic=False)


def test_the_split_installs_through_the_last_image_and_streams_the_rest():
    from inference.vision_batched import MtmdEncoder

    a, b = _media([], "a"), _media([], "b")
    split = MtmdEncoder._three_way([[1, 2], a, [3], b, [4, 5]])
    assert split.pre == [[1, 2], a, [3], b] and split.text2 == [4, 5]


def test_an_image_with_no_text_after_it_is_refused_and_freed():
    from inference.vision_batched import MtmdEncoder

    freed: list = []
    with pytest.raises(VisionInstallError, match="no text after the final image"):
        MtmdEncoder._three_way([[1], _media(freed, "a"), [2], _media(freed, "b")])
    assert freed == ["a", "b"]


def test_a_prompt_with_no_image_is_refused():
    from inference.vision_batched import MtmdEncoder

    with pytest.raises(VisionInstallError, match="no media chunk"):
        MtmdEncoder._three_way([[1, 2]])


class _MtmdCtx:
    """ouro_llama's Mtmd as tokenize_chunks reads it, recording frees."""

    def __init__(self, chunk_types, *, fail_tokenize=False, mrope=True):
        self.freed: list = []
        self.chunk_types = chunk_types
        self.fail_tokenize = fail_tokenize
        self.mrope = mrope

    def bitmap(self, data):
        return _Freed(self.freed, f"bitmap {data.decode()}")

    def tokenize(self, text, bitmaps, add_special, parse_special):
        from types import SimpleNamespace

        if self.fail_tokenize:
            raise RuntimeError("bad marker count")
        chunks = [
            SimpleNamespace(
                type=t,
                n_tokens=3,
                text_tokens=lambda i=i: [10 + i],
                copy=lambda i=i: _Freed(self.freed, f"copy {i}"),
            )
            for i, t in enumerate(self.chunk_types)
        ]
        container = _Chunks(chunks)
        container.freed = self.freed
        return container

    def use_non_causal(self, chunk):
        return False

    def use_mrope(self):
        return self.mrope


class _Chunks(list):
    def free(self):
        self.freed.append("chunks")


def _encoder(ctx):
    from inference.vision_batched import MtmdEncoder

    enc = MtmdEncoder("/proj.gguf")
    enc._ctx = ctx
    return enc


def test_tokenize_frees_every_bitmap_and_the_container():
    from ouro_llama.mtmd import CHUNK_IMAGE, CHUNK_TEXT

    ctx = _MtmdCtx([CHUNK_TEXT, CHUNK_IMAGE, CHUNK_TEXT])
    segs = _encoder(ctx).tokenize_chunks("see <m> now", [b"x"], add_special=True)
    assert segs[0] == [10] and segs[2] == [12]
    assert isinstance(segs[1], MediaChunk) and segs[1].needs_atomic  # M-RoPE
    assert ctx.freed == ["chunks", "bitmap x"]
    segs[1].free()
    assert ctx.freed[-1] == "copy 1"


@pytest.mark.parametrize(
    "ctx, refusal",
    [
        (_MtmdCtx([], fail_tokenize=True), "mtmd_tokenize failed"),
        (_MtmdCtx([0, 2]), "unsupported chunk type 2"),  # an audio chunk
    ],
    ids=["tokenize-fails", "unsupported-chunk"],
)
def test_a_failed_tokenize_still_frees_what_it_made(ctx, refusal):
    with pytest.raises(VisionInstallError, match=refusal):
        _encoder(ctx).tokenize_chunks("see <m>", [b"x", b"y"], add_special=True)
    assert {"bitmap x", "bitmap y"} <= set(ctx.freed)
