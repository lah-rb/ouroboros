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

from core.config import GenerationConfig, ModelConfig
from inference.batched_engine import BatchedEngine, PersonaHead, SeqSlot
from inference.vision_batched import (
    MediaChunk,
    SplitPrompt,
    VisionInstallError,
    install_multimodal_prefix,
)
from tests.test_batched_engine import FakeCtx, _engine_with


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
    the decode-thread contract without the thread."""

    MEDIA_SENTINEL = BatchedEngine.MEDIA_SENTINEL

    class _MemCtx:
        """Just enough context for the install preflight: an empty seq."""

        def memory_seq_pos_max(self, seq):
            return -1

        def memory_seq_rm(self, seq, p0, p1):
            return True

    def __init__(self):
        self.ops = []
        self._llama = type("L", (), {})()
        self._llama._ctx = self._MemCtx()

    def control(self, fn):
        fut: Future = Future()
        try:
            self.ops.append(fn)
            fut.set_result(fn())
        except Exception as exc:  # noqa: BLE001 — mirror engine behaviour
            fut.set_exception(exc)
        return fut

    def eval_tokens_on_slot(self, slot, tokens):
        slot.input_ids.extend(tokens)
        slot.n_tokens += len(tokens)

    def eval_embd_on_slot(self, slot, embd, n_rows, n_embd):
        slot.input_ids.extend([self.MEDIA_SENTINEL] * n_rows)
        slot.n_tokens += n_rows
        slot.has_media = True


class _FakeEncoder:
    def __init__(self, atomic_delta=None):
        self.encoded = []
        self.atomic_delta = atomic_delta

    def encode(self, chunk, n_embd_inp):
        self.encoded.append(chunk)
        return b"embd"  # opaque; inline engine ignores it

    def decode_image_atomic(self, lctx, chunk, embd, n_past, seq_id, n_batch):
        delta = self.atomic_delta if self.atomic_delta is not None else chunk.n_tokens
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
        install_multimodal_prefix(eng, _FakeEncoder(atomic_delta=7), slot, split, 16, 8)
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


def test_atomic_install_still_refuses_impossible_position_advances():
    """delta <= 0 or delta > n_tokens is not a divergence, it is
    corruption — the install must fail (pool fallback), never book it."""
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


# ── run_vision_completion routing (P2) ───────────────────────────────


@pytest.mark.asyncio
async def test_flag_off_never_touches_the_batched_path(monkeypatch):
    """vision_batched=False must leave the pool path as the ONLY path —
    the cousin of test_vision_path's inertness golden."""
    from core import inference as ci

    called = {"batched": 0}

    async def _boom(*a, **k):
        called["batched"] += 1
        raise AssertionError("batched path entered with the flag off")

    monkeypatch.setattr(ci, "_run_vision_batched", _boom)

    class _Cfg:
        vision_batched = False
        mmproj_path = ""
        family = "muse-glimmer"
        name = "test"

    # No mmproj configured -> the pool path's own guard raises RuntimeError
    # BEFORE any batched consideration; the batched fn must stay uncalled.
    class _Backend:
        config = type("C", (), {"model": _Cfg()})()

    async def _gb(model=None):
        return _Backend()

    monkeypatch.setattr(ci, "_get_backend", _gb)
    with pytest.raises(RuntimeError, match="vision is not configured"):
        await ci.run_vision_completion(
            messages=[{"role": "user", "content": [{"type": "text", "text": "x"}]}]
        )
    assert called["batched"] == 0


@pytest.mark.asyncio
async def test_batched_failure_falls_back_to_the_private_path(monkeypatch):
    """A None from the batched helper must fall THROUGH to the private path
    (here: reach it and fail on its own terms), never surface a batched-shaped
    error. (Until 2026-12-11 the pool/handler path came after the private one;
    it went with the fork.)"""
    from core import inference as ci

    seen = {"batched": 0, "private": 0}

    async def _none(*a, **k):
        seen["batched"] += 1
        return None

    async def _private(*a, **k):
        seen["private"] += 1
        raise RuntimeError("private-path-reached")

    monkeypatch.setattr(ci, "_run_vision_batched", _none)
    monkeypatch.setattr(ci, "_run_vision_private", _private)

    class _Cfg:
        vision_batched = True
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

    async def _gb(model=None):
        return _Backend()

    def _never(*a, **k):
        raise AssertionError("no vision context outside the private path")

    _Backend.acquire_vision_instance = _never
    monkeypatch.setattr(ci, "_get_backend", _gb)
    # A tiny valid data URI gets past intake; the batched helper returns
    # None; the request must then reach the PRIVATE path (our sentinel) —
    # proving fall-through, not error surfacing.
    uri = "data:image/png;base64," + base64.b64encode(b"png?").decode()
    with pytest.raises(RuntimeError, match="private-path-reached"):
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
    assert seen == {"batched": 1, "private": 1}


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
    pool = MtmdEncoderPool(mmproj_path="/fake.gguf", size=2)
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
    pool = MtmdEncoderPool(mmproj_path="/fake.gguf", size=1)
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
    """A leaked lease silently shrinks the pool until vision deadlocks —
    the acquire_vision_instance failure shape. Release must survive a
    raise inside the lease."""
    from inference.vision_batched import MtmdEncoder, MtmdEncoderPool

    monkeypatch.setattr(MtmdEncoder, "ensure", lambda self, m: None)
    pool = MtmdEncoderPool(mmproj_path="/fake.gguf", size=1)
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
    pool = MtmdEncoderPool(mmproj_path="/fake.gguf", size=3)
    await pool.ensure(object())
    await pool.ensure(object())
    assert calls["n"] == 3, "each member once, second ensure a no-op"


def _vision_rig(monkeypatch, generate, pool=None):
    """_run_vision_batched over fakes: one seat, a no-op install, and
    ``generate(**kw)`` standing in for the engine's generation. ``pool``: the
    model's encoder pool the backend hands out (a one-copy double by
    default)."""
    import contextlib
    from types import SimpleNamespace

    from core import inference as ci
    from inference import vision_batched as vb

    calls = []

    class _Encoder:
        def split_prompt(self, *a):
            return SimpleNamespace(text2=[1, 2], free=lambda: None)

    class _Pool:
        marker = "<__media__>"

        async def ensure(self, model):
            return None

        @contextlib.asynccontextmanager
        async def lease(self):
            yield _Encoder()

    class _Engine:
        def control(self, fn):
            import concurrent.futures

            fut = concurrent.futures.Future()
            fut.set_result(fn())
            return fut

        def prepare_seat(self, inst, persona):
            # The head forked onto the seat: before the install (inside the
            # request's guard) and again as the scrub when the seat goes back.
            calls.append(("head" if guard["live"] else "scrub", persona))

    seat = SimpleNamespace(n_tokens=0)
    # The backend's generation guard as a refresh drain reads it: a count.
    guard = {"live": 0}

    encoders = pool if pool is not None else _Pool()

    class _Backend:
        _engine = _Engine()
        _vision_batched_stats = None  # the batched path's counters, as declared
        _vision_installing: set = set()
        _primary_instance = SimpleNamespace(
            _model=SimpleNamespace(int={"n_embd_inp": 8}.__getitem__), n_batch=512
        )

        @contextlib.asynccontextmanager
        async def generation_guard(self, *, nested: bool = False):
            guard["live"] += 1
            try:
                yield
            finally:
                guard["live"] -= 1

        async def generate_async(self, **kw):
            calls.append(("generate", guard["live"], kw["options"].nested_guard))
            return await generate(**kw)

        async def vision_encoders(self):
            await encoders.ensure(None)
            return encoders

        async def release_instance(self, inst):
            calls.append(("release", inst is seat))

    async def _seat(backend, mcfg):
        return seat

    async def _install(*a, **k):
        calls.append(("install", guard["live"]))
        return None

    prompts = []
    real_render = vb.render_vision_prompt

    def _render(*a, **k):
        prompts.append(real_render(*a, **k))
        return prompts[-1]

    monkeypatch.setattr(ci, "_acquire_vision_seat", _seat)
    monkeypatch.setattr(vb, "install_multimodal_prefix", _install)
    monkeypatch.setattr(vb, "render_vision_prompt", _render)
    monkeypatch.setattr(
        "inference.vision_images.resolve_image_part", lambda part, roots, limit: b"png"
    )
    mcfg = ModelConfig.model_construct(
        family="muse-glimmer", name="muse", vision_image_roots=[]
    )
    msgs = [{"role": "user", "content": [
        {"type": "text", "text": "x"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,eA=="}},
    ]}]  # fmt: skip
    return SimpleNamespace(
        backend=_Backend(), mcfg=mcfg, msgs=msgs, calls=calls, prompts=prompts
    )


@pytest.mark.asyncio
async def test_a_degenerate_generation_raises_and_never_falls_back(monkeypatch):
    """Live 2026-10-02 (tensor split): a table transcription looped on empty
    cells, the batched helper swallowed the DegenerateGenerationError and
    returned None, and the pool path -- which tensor split cannot build --
    answered "cannot build a vision context". The abort is a verdict on the
    generation: it must surface as itself, and the seat must still be
    scrubbed and released."""
    from core import inference as ci
    from inference.repetition import DegenerateGenerationError

    async def _loop(**kw):
        raise DegenerateGenerationError("cycle period 4 x 12", tokens_generated=557)

    rig = _vision_rig(monkeypatch, _loop)
    with pytest.raises(DegenerateGenerationError, match="cycle period 4 x 12"):
        await ci._run_vision_batched(
            rig.backend, rig.mcfg, rig.msgs, None, [], 100, 0.0
        )
    assert rig.calls[-2:] == [("scrub", "vision"), ("release", True)]
    assert rig.backend._vision_batched_stats["fallbacks"] == 0


@pytest.mark.asyncio
async def test_install_and_generation_are_one_guarded_span(monkeypatch):
    """Soak, 2026-12-13 01:23. A proactive refresh drains on the guard's
    count alone ("1 seat(s) out, 0 generation(s) live"), and the batched
    path's install ran outside any guard: the drain read the seat of a vision
    request that sat between its install and its generation as an idle
    session's, and rebuilt the context under it. The image's cells were gone,
    the stream decoded its four tail tokens from position 0 and was aborted
    as a run of one token.

    The request's GPU work is one span, as on the private path: the head is
    forked again inside the guard (a rebuild may have run while the request
    waited at the gate with its seat in hand), then the install, then the
    generation, which is told the guard is already held (waiting at the gate
    a second time, with the count up, would hold a drain to its deadline)."""
    from core import inference as ci

    async def _answer(**kw):
        return "a figure"

    rig = _vision_rig(monkeypatch, _answer)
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


def test_the_vision_prompt_forces_the_answer_channel_only_at_effort_zero():
    """Effort 0 forces muse's content channel; a thinking effort opens it.
    The config is pinned: an absent effort is the SERVING config's
    default_effort since 2026-12-04 (D1), so the active config must not leak
    in (muse's own rests at 10, which thinks)."""
    from core.config import ModelConfig
    from inference.vision_batched import render_vision_prompt

    cfg = ModelConfig.model_construct(
        thinking="per_request", thinking_available=True, default_effort=None
    )
    bare = render_vision_prompt(
        "muse-glimmer", "", "see <m>", "<m>", 1, effort=0, model_cfg=cfg
    )
    assert (
        bare
        == "<|start|>user<|message|>see <m><|eot|><|start|>assistant to=user<|message|>"
    )
    opened = render_vision_prompt(
        "muse-glimmer", "", "see <m>", "<m>", 1, effort=50, model_cfg=cfg
    )
    assert opened.startswith("<|start|>system<|message|>Reasoning strength: medium")
    assert '# Valid recipients: "self", "user".' in opened
    assert opened.endswith("<|start|>assistant"), "the model chooses to=self itself"
    # a system message renders (it raised TypeError before: keyword-only API)
    sys_ = render_vision_prompt(
        "muse-glimmer", "You read tables.", "see <m>", "<m>", 1, effort=0, model_cfg=cfg
    )
    assert sys_.startswith("<|start|>system<|message|>You read tables.")
    assert sys_.endswith("assistant to=user<|message|>")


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
    rig = _vision_rig(monkeypatch, _gen)
    out = await ci._run_vision_batched(
        rig.backend, rig.mcfg, rig.msgs, 50, [], 100, 1.0
    )
    assert out.text == "VERDICT: ok"
    assert rig.prompts[-1].endswith("<|start|>assistant")
    # without a level nothing is stripped beyond vision_clean (forced channel)
    rig2 = _vision_rig(monkeypatch, _gen)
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
    rig = _vision_rig(monkeypatch, _gen)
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
    rig = _vision_rig(monkeypatch, _gen)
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
