"""The renderer-driven PRIVATE vision path (2026-10-06).

The pool path used to hand the whole request to llama-cpp-python's MTMD
handler: its prompt (the GGUF chat template), its decode loop (stopping on any
end-of-generation token) and only vision_clean on the way out. A reasoning
level opened the model's thinking and nothing brought the answer back: muse on
the Mac found the right table defects, ended "Let's produce final.", and
stopped. The private path renders through the repo's family renderer,
installs the media through the instance's own mtmd context, decodes with
LLMVP's generate loop and finishes with the ONE answer finisher both paths
share. These tests pin that contract on fakes.
"""

from __future__ import annotations

import contextlib
from types import SimpleNamespace

import numpy as np
import pytest

from core.config import GenerationConfig, ModelConfig
from inference.vision_batched import MediaChunk, SplitPrompt, VisionInstallError
from conftest import schema_config  # noqa: E402

RAW_MUSE = (
    " to=self<|message|>The header sits one column left; draft verdict ok -- no, "
    "it is fixed.<|eom|><|start|>assistant to=user<|message|>VERDICT: fixed<|eot|>"
)


class _Ctx:
    def __init__(self):
        self.rm = []

    def memory_seq_rm(self, seq, p0, p1):
        self.rm.append((seq, p0, p1))
        return True


class _Inst:
    """A private vision instance as the backend builds it (_create_vision_instance):
    a context of its own; its install leases a projector copy from the
    model's pool (_encoder_pool)."""

    def __init__(self):
        self.n_tokens = 5  # stale state from a previous user
        self.input_ids = np.zeros(4096, dtype=np.intc)
        self.n_batch = 64
        self._ctx = _Ctx()
        self._model = SimpleNamespace(int={"n_embd_inp": 8}.__getitem__)
        self.evals = []

    def eval(self, toks):
        self.evals.append((self.n_tokens, list(toks)))
        self.n_tokens += len(toks)


def _encoder_pool(size: int):
    """The model's pool of projector copies (MtmdEncoderPool), each copy
    already loaded."""
    from inference.vision_batched import MtmdEncoderPool

    pool = MtmdEncoderPool("mmproj.gguf", size=size)
    for enc in pool._encoders:
        enc._ctx, enc._marker = "MTMD", "<__media__>"
    return pool


def _rig(monkeypatch, generate=None, decode=None, *, encoders=1, contexts=1):
    """_run_vision_private over fakes: ``contexts`` private vision contexts
    (checked out one per request) and a pool of ``encoders`` projector copies
    (``r.pool``)."""
    import asyncio

    from core import inference as ci
    import inference.vision_batched as vb

    insts = [_Inst() for _ in range(contexts)]
    inst = insts[0]
    pool = _encoder_pool(encoders)
    seen = {"gen": [], "atomic": [], "prompts": [], "freed": 0}

    class _Backend:
        _vision_private_stats = None  # the private path's counters, as declared

        def __init__(self):
            self._free = asyncio.Queue()
            for i in insts:
                self._free.put_nowait(i)

        @contextlib.asynccontextmanager
        async def acquire_vision_instance(self):
            got = await self._free.get()
            try:
                yield got
            finally:
                self._free.put_nowait(got)

        async def vision_encoders(self):
            await pool.ensure(None)
            return pool

        @contextlib.asynccontextmanager
        async def generation_guard(self):
            yield

        def generate_sync(self, instance, toks, max_tokens, temperature, **kw):
            seen["gen"].append((instance.n_tokens, list(toks), kw))
            instance._last_completion_tokens = [1, 2, 3]
            return generate(**kw) if generate else RAW_MUSE

    def _split(self, prompt_text, images, add_special):
        seen["prompts"].append(prompt_text)
        return SplitPrompt(
            pre=[[1, 2, 3], MediaChunk(ptr=None, n_tokens=10, needs_atomic=False)],
            text2=[7, 8],
        )

    def _encode(self, chunk, n_embd):
        return np.zeros(chunk.n_tokens * n_embd, dtype=np.float32)

    def _atomic(self, lctx, chunk, embd, n_past, seq, n_batch):
        seen["atomic"].append((n_past, seq))
        if decode:
            return decode(n_past)
        return n_past + chunk.n_tokens

    monkeypatch.setattr(vb.MtmdEncoder, "split_prompt", _split)
    monkeypatch.setattr(vb.MtmdEncoder, "encode", _encode)
    monkeypatch.setattr(vb.MtmdEncoder, "decode_image_atomic", _atomic)
    monkeypatch.setattr(
        SplitPrompt, "free", lambda self: seen.__setitem__("freed", seen["freed"] + 1)
    )
    monkeypatch.setattr(
        "inference.vision_images.resolve_image_part", lambda part, roots, limit: b"png"
    )
    mcfg = ModelConfig.model_construct(
        family="muse-glimmer", name="muse", mmproj_path="mmproj.gguf",
        vision_image_roots=[], vision_max_image_bytes=1024,
    )  # fmt: skip
    msgs = [{"role": "user", "content": [
        {"type": "text", "text": "Check this table."},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,eA=="}},
    ]}]  # fmt: skip
    return SimpleNamespace(
        ci=ci,
        backend=_Backend(),
        inst=inst,
        insts=insts,
        pool=pool,
        mcfg=mcfg,
        msgs=msgs,
        seen=seen,
    )


@pytest.mark.asyncio
async def test_a_reasoning_level_returns_the_final_channel_only(monkeypatch):
    r = _rig(monkeypatch)
    monkeypatch.setattr(r.ci, "_get_delimiter", lambda: "x")
    monkeypatch.setattr(r.ci, "_get_fsm_family", lambda: "muse-glimmer")
    out = await r.ci._run_vision_private(
        r.backend, r.mcfg, r.msgs, "medium", ["<|eot|>"], 4000, 1.0
    )
    assert out.text == "VERDICT: fixed"
    assert out.handler == "private-renderer" and out.generated_tokens == 3
    # the prompt is the repo's renderer, thinking channel OPEN (no to=user)
    assert r.seen["prompts"][-1].endswith("<|start|>assistant")
    assert "Reasoning strength" in r.seen["prompts"][-1]


@pytest.mark.asyncio
async def test_install_order_positions_and_continuation(monkeypatch):
    r = _rig(monkeypatch)
    out = await r.ci._run_vision_private(r.backend, r.mcfg, r.msgs, None, [], 400, 0.0)
    # the stale context was scrubbed before the install (n_tokens 5 -> 0)
    assert r.inst._ctx.rm[0] == (0, 0, -1)
    assert r.inst.evals == [(0, [1, 2, 3])]  # text before the image at pos 0
    assert r.seen["atomic"] == [(3, 0)]  # the image at pos 3, seq 0
    # generation CONTINUES from the installed prefix with the tail only
    n_at_gen, toks, kw = r.seen["gen"][0]
    assert (n_at_gen, toks) == (13, [7, 8])
    assert kw["options"].static_in_prompt is False
    assert out.prompt_tokens == 15
    # and the context is handed on clean
    assert r.inst.n_tokens == 0 and len(r.inst._ctx.rm) == 2
    assert r.seen["freed"] == 1
    # without a level the prompt forces the answer channel
    assert r.seen["prompts"][-1].endswith("to=user<|message|>")


@pytest.mark.asyncio
async def test_a_failed_install_is_not_served_and_is_counted(monkeypatch):
    r = _rig(monkeypatch, decode=lambda n_past: n_past)  # image moved nothing
    out = await r.ci._run_vision_private(r.backend, r.mcfg, r.msgs, None, [], 400, 0.0)
    assert out is None
    assert r.backend._vision_private_stats["fallbacks"] == 1
    assert r.inst.n_tokens == 0  # scrubbed even on the way out


@pytest.mark.asyncio
async def test_a_projector_pool_that_cannot_load_is_not_served(monkeypatch):
    r = _rig(monkeypatch)

    async def _unloadable():
        raise VisionInstallError("mtmd_init_from_file failed for mmproj.gguf")

    r.backend.vision_encoders = _unloadable
    out = await r.ci._run_vision_private(r.backend, r.mcfg, r.msgs, None, [], 400, 0.0)
    assert out is None and r.seen["gen"] == []
    assert r.backend._vision_private_stats["fallbacks"] == 1


@pytest.mark.asyncio
async def test_a_degenerate_generation_raises_and_never_falls_back(monkeypatch):
    from inference.repetition import DegenerateGenerationError

    def _loop(**kw):
        raise DegenerateGenerationError("cycle period 4 x 12", tokens_generated=99)

    r = _rig(monkeypatch, generate=_loop)
    with pytest.raises(DegenerateGenerationError):
        await r.ci._run_vision_private(r.backend, r.mcfg, r.msgs, None, [], 400, 0.0)
    assert r.inst.n_tokens == 0


@pytest.mark.asyncio
async def test_a_request_the_private_path_cannot_serve_fails_with_a_clear_error(
    monkeypatch,
):
    """Since 2026-12-11 nothing comes after the private path: the fork's mtmd
    handler path (its fallback, and paddle's pinned path until 2026-12-01) went
    with the fork, and `vision_path: handler` is refused at load."""
    from core import inference as ci

    entered = {"private": 0}

    async def _private(*a, **k):
        entered["private"] += 1
        return None

    monkeypatch.setattr(ci, "_run_vision_private", _private)

    class _Cfg:
        vision_batched = False
        vision_path = "auto"
        mmproj_path = "/x/mmproj.gguf"
        family = "paddleocr"
        name = "paddle"
        vision_image_roots = []
        vision_max_image_bytes = 1024

    class _Backend:
        config = type(
            "C",
            (),
            {
                "model": _Cfg(),
                "generation": GenerationConfig.model_construct(
                    max_tokens_default=32, temperature_default=0.0
                ),
            },
        )()

        def acquire_vision_instance(self):
            raise AssertionError("no vision context outside the private path")

    be = _Backend()

    async def _gb(model=None):
        return be

    monkeypatch.setattr(ci, "_get_backend", _gb)
    monkeypatch.setattr(
        "inference.vision_images.resolve_image_part", lambda part, roots, limit: b"png"
    )
    with pytest.raises(RuntimeError, match="the private path did not serve"):
        await ci.run_vision_completion(
            messages=[{"role": "user", "content": [
                {"type": "text", "text": "OCR:"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,eA=="}},
            ]}]  # fmt: skip
        )
    assert entered["private"] == 1


def test_the_shared_intake_serves_one_user_message_and_refuses_history(monkeypatch):
    from core import inference as ci

    monkeypatch.setattr(
        "inference.vision_images.resolve_image_part", lambda part, roots, limit: b"png"
    )
    mcfg = SimpleNamespace(vision_image_roots=[], vision_max_image_bytes=1024)
    img = {"type": "image_url", "image_url": {"url": "data:image/png;base64,eA=="}}
    one = [{"role": "system", "content": "You read tables."},
           {"role": "user", "content": [{"type": "text", "text": "see"}, img]}]  # fmt: skip
    assert ci._vision_intake(one, mcfg, "<m>", "[", "]") == (
        "You read tables.",
        "see [<m>]",
        [b"png"],
    )
    history = one + [{"role": "assistant", "content": "ok"}]
    assert ci._vision_intake(history, mcfg, "<m>", "", "") is None
    no_image = [{"role": "user", "content": [{"type": "text", "text": "x"}]}]
    assert ci._vision_intake(no_image, mcfg, "<m>", "", "") is None
    # media_first (PaddleOCR-VL's template): images ahead of the text, no separator
    ocr = [{"role": "user", "content": [{"type": "text", "text": "OCR:"}, img]}]
    assert ci._vision_intake(ocr, mcfg, "<m>", "", "", media_first=True)[1] == "<m>OCR:"


def test_paddle_renders_its_own_template_and_leaves_the_brackets_to_mtmd():
    # mtmd emits <|IMAGE_START|>/<|IMAGE_END|> around every paddle image; the
    # schema writing them too doubled them (2026-12-01)
    from core import inference as ci
    from inference.vision_batched import render_vision_prompt

    assert ci._vision_media_wrappers("paddleocr") == ("", "")
    assert ci._vision_media_first("paddleocr") is True
    assert ci._vision_media_first("gemma") is False
    out = render_vision_prompt("paddleocr", "", "<__media__>OCR:", "<__media__>", 1)
    assert out == "<|begin_of_sentence|>User: <__media__>OCR:\nAssistant:\n"


@pytest.mark.asyncio
async def test_the_whole_request_runs_under_the_generation_guard(monkeypatch):
    """Refreshes and latch heals drain on _active_generations alone. The
    install ran outside the guard, a proactive refresh freed Metal under a
    live llama_decode, and the Mac's LLMVP died of SIGSEGV (2026-10-06)."""
    r = _rig(monkeypatch)
    depth = {"n": 0}
    calls = []

    @contextlib.asynccontextmanager
    async def _guard():
        depth["n"] += 1
        try:
            yield
        finally:
            depth["n"] -= 1

    r.backend.generation_guard = _guard
    enc = r.pool._encoders[0]
    rm, ev, encode = r.inst._ctx.memory_seq_rm, r.inst.eval, enc.encode

    def _rm(*a):
        calls.append(("scrub", depth["n"]))
        return rm(*a)

    def _ev(toks):
        calls.append(("eval", depth["n"]))
        return ev(toks)

    def _encode(chunk, n_embd):
        calls.append(("encode", depth["n"]))
        return encode(chunk, n_embd)

    r.inst._ctx.memory_seq_rm, r.inst.eval, enc.encode = _rm, _ev, _encode
    out = await r.ci._run_vision_private(r.backend, r.mcfg, r.msgs, None, [], 400, 0.0)
    assert out is not None
    # (until 2026-12-11 the fork's handler-mtmd adoption ran first, guarded too)
    assert [c for c, _ in calls] == ["scrub", "eval", "encode", "scrub"]
    assert all(d == 1 for _, d in calls), calls


@pytest.mark.asyncio
async def test_a_hot_secondary_is_served_by_the_private_path(monkeypatch):
    """loadModel + visionCompletion(model: ...): a secondary went straight to
    the handler path, which ouro_llama does not have, so it raised (the OCR
    backup loop loads its OCR model as a secondary). The private path serves
    it from the secondary's own backend and config; only the FSM split, which
    reads the ACTIVE config's family, is left out, as on the handler path."""
    r = _rig(monkeypatch)
    ci = r.ci
    r.mcfg.name = "ovis-ocr2"
    r.mcfg.vision_path = "auto"
    r.mcfg.vision_batched = False
    r.backend.config = schema_config(
        model=r.mcfg,
        generation=GenerationConfig.model_construct(
            max_tokens_default=321, temperature_default=0.0
        ),
    )

    class _Primary:
        def acquire_vision_instance(self):
            raise AssertionError("the primary's vision contexts were reached")

    primary = _Primary()

    async def _gb(model=None):
        return r.backend if model == "ovis-ocr2" else primary

    monkeypatch.setattr(ci, "_get_backend", _gb)
    answers = []
    finish = ci._vision_answer

    def _answer(raw, family, think, *, fsm):
        answers.append((think, fsm))
        return finish(raw, family, think, fsm=fsm)

    monkeypatch.setattr(ci, "_vision_answer", _answer)

    def _no_fsm(*a, **k):
        raise AssertionError("the active config's FSM split ran on a secondary")

    monkeypatch.setattr(ci, "_strip_delimiter", _no_fsm)
    out = await ci.run_vision_completion(messages=r.msgs, model="ovis-ocr2", effort=60)
    assert out.handler == "private-renderer" and out.vision_model == "ovis-ocr2"
    assert answers == [(True, False)], "a thinking request, finished without FSM"
    assert r.seen["gen"][0][0] == 13, "decoded on the secondary's own instance"
    assert r.seen["gen"][0][2]["options"].static_in_prompt is False
    assert r.backend._vision_private_stats == {
        "served": 1,
        "fallbacks": 0,
        "install_ms_last": r.backend._vision_private_stats["install_ms_last"],
    }


@pytest.mark.asyncio
async def test_a_served_request_marks_its_model_vision_served(monkeypatch):
    """The memory governor holds a loaded model's first-vision memory free
    until its backend says it has served a vision request
    (core/resident_models.py _owed_first_vision)."""
    r = _rig(monkeypatch)
    ci = r.ci
    r.mcfg.name = "ovis-ocr2"
    r.mcfg.vision_path = "auto"
    r.mcfg.vision_batched = False
    r.backend.config = schema_config(
        model=r.mcfg,
        generation=GenerationConfig.model_construct(
            max_tokens_default=321, temperature_default=0.0
        ),
    )
    r.backend.vision_served = False

    async def _gb(model=None):
        return r.backend if model == "ovis-ocr2" else object()

    monkeypatch.setattr(ci, "_get_backend", _gb)
    await ci.run_vision_completion(messages=r.msgs, model="ovis-ocr2")
    assert r.backend.vision_served is True
