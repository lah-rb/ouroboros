"""Batched vision: multimodal prefixes installed into the shared text engine.

The dedicated vision path held one private single-seq context per request
and paid a ~1.2 GiB compute buffer per context — a second context did not
fit a 24 GB card (three ggml aborts, 2026-08-26), so vision throughput was
pinned to one stream. This module is the other half of the answer the
batched TEXT engine already gave: many sequences, one context, shared
weight reads. Since 2026-12-21 it is the only vision path (the private one
went on the operator's ruling that an image is priced once and its tokens
live in the model's KV).

The pipeline (probe-verified 2026-08-26, probe_vision_kv_integrity.py —
neighbour seqs stay byte-identical through an install):

  render (family renderer, NOT the GGUF Jinja the handler uses)
    -> mtmd_tokenize (direct; add_special keyed to THE SEAT, never a
       context-emptiness heuristic, and never through a chat handler that
       clears the whole context -- as the fork's did, until 2026-12-11)
    -> [text1 | image | text2] split
    -> text1 + image installed PRE-admission via engine control ops
       (image: encode OFF the decode thread under a lock, embeddings
       copied out of mtmd scratch, then fed as ≤n_batch embd sub-batches
       — or one atomic mtmd_helper_decode_image_chunk for models that
       need non-causal attention or M-RoPE)
    -> text2 becomes the stream's ordinary prompt_tokens, so pressure
       rollback can never cross an image row.

Negative media pseudo-ids never leave this module; the engine's
MEDIA_SENTINEL is what lands in slot.input_ids for image rows.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional

log = logging.getLogger(__name__)

#: How long closing a model's encoder pool waits for the copies requests hold
#: (an encode or install finishing, or failing on the shut-down engine) before it
#: refuses to free them (MtmdEncoderPool.aclose).
ENCODER_CLOSE_WAIT_S = 120.0


class VisionInstallError(RuntimeError):
    """The install could not complete: the request is not served, and this is
    its error (until 2026-12-21 the private path served it instead)."""


def projector_device_option(name: Optional[str], use_gpu: bool) -> dict:
    """The mtmd option that puts the projector on ggml device ``name``
    (model.vision_projector_device), or {} for mtmd's default (the first GPU).
    The shim resolves the name and refuses one this host lacks. A bundle whose
    shim predates the option (cap mtmd_device) cannot place the projector:
    refused unless the device asked for is the default anyway. (Until
    2026-12-12 this was MTMD_BACKEND_DEVICE, which libmtmd stopped reading at
    llama.cpp 681c29d36, 2026-08-21: every projector landed on the first GPU.)"""
    if not name or not use_gpu:
        return {}
    from inference.llama_compat import ouro_module

    bundle = ouro_module().loaded()
    if bundle.has("mtmd_device"):
        return {"device": str(name)}
    gpus = bundle.gpu_devices()
    if gpus and gpus[0]["name"].lower() == str(name).lower():
        return {}
    raise VisionInstallError(
        f"vision_projector_device {name!r}: the ouro_llama bundle "
        f"{bundle.path.name} cannot place the projector (its shim predates "
        f"mtmd's device option), so it would land on "
        f"{gpus[0]['name'] if gpus else 'the first GPU'}; rebuild the bundle "
        f"(llmvp.py --build-bundle)"
    )


@dataclass
class MediaChunk:
    """One image chunk from mtmd_tokenize, copied so it outlives the
    container; free() must be called exactly once."""

    ptr: Any
    n_tokens: int
    needs_atomic: bool
    # attention across the image is non-causal (gemma): the whole chunk must fit
    # one micro-batch (llama.cpp aborts the process otherwise)
    non_causal: bool = False
    _freed: bool = field(default=False, repr=False)

    def free(self) -> None:
        if not self._freed:
            if hasattr(self.ptr, "free"):  # an ouro_llama Chunk (owned copy)
                self.ptr.free()
            self._freed = True


@dataclass
class SplitPrompt:
    """The three-way split. text2 is the generation tail and is always
    non-empty for a well-formed prompt (it ends with the generation
    head); segments in `pre` alternate text token lists and MediaChunks
    in prompt order."""

    pre: List[Any]  # List[int] segments and MediaChunk entries
    text2: List[int]

    def free(self) -> None:
        for seg in self.pre:
            if isinstance(seg, MediaChunk):
                seg.free()


class MtmdEncoder:
    """One projector copy (an mtmd context) + its encode lock.

    The mtmd context binds the MODEL (not a llama_context), so one encoder
    serves any of the batched context's seats (they lease it from the
    model's MtmdEncoderPool). Encodes are
    serialized by `lock` (the helper APIs are not thread-safe against
    themselves) but run OFF the engine's decode thread — only the short
    embedding decode enters a control op."""

    def __init__(
        self,
        mmproj_path: str,
        n_threads: int = 4,
        projector_device: Optional[str] = None,
        use_gpu: bool = True,
        image_max_tokens: Optional[int] = None,
    ) -> None:
        self.mmproj_path = mmproj_path
        self.n_threads = n_threads
        self.projector_device = projector_device
        self.use_gpu = use_gpu
        # model.vision_image_max_tokens: mtmd's per-image token budget (dynamic-resolution projectors);
        # None leaves the projector's own.
        self.image_max_tokens = int(image_max_tokens) if image_max_tokens else None
        self.lock = threading.Lock()
        self._ctx: Any = None
        self._marker: Optional[str] = None
        self._init_lock = threading.Lock()

    def ensure(self, llama_model: Any) -> None:
        """Idempotent lazy init: the projector context (ouro_llama's Mtmd,
        through inference/llama_compat). `llama_model` is the compat Llama's
        model (weights owner). The projector goes on the device
        projector_device names (projector_device_option)."""
        if self._ctx is not None:
            return
        with self._init_lock:
            if self._ctx is not None:
                return
            from inference.llama_compat import mtmd_class

            dev_opt = projector_device_option(self.projector_device, self.use_gpu)
            try:
                ctx = mtmd_class()(
                    self.mmproj_path,
                    llama_model,
                    {
                        "use_gpu": bool(self.use_gpu),
                        **dev_opt,
                        "print_timings": False,
                        "n_threads": int(self.n_threads),
                        "warmup": True,
                        **(
                            {"image_max_tokens": self.image_max_tokens}
                            if self.image_max_tokens
                            else {}
                        ),
                    },
                )
            except Exception as exc:  # noqa: BLE001
                raise VisionInstallError(
                    f"mtmd_init_from_file failed for {self.mmproj_path}: {exc}"
                ) from exc
            self._ctx = ctx
            self._marker = ctx.marker
            log.info(
                "👁  mtmd context ready (projector=%s, ouro_llama)",
                self.projector_device or "default",
            )

    @property
    def marker(self) -> str:
        assert self._marker is not None, "ensure() first"
        return self._marker

    def close(self) -> None:
        """Free the projector context (its weights, on its device). Before the
        model it binds is freed; ensure() would make a new one."""
        if self._ctx is not None:
            self._ctx.close()
            self._ctx = None

    def split_prompt(
        self, prompt_text: str, images: List[bytes], add_special: bool
    ) -> SplitPrompt:
        """mtmd_tokenize the marker-bearing prompt against the images and
        return the three-way split. Chunks are copied out of the
        container; the caller owns SplitPrompt.free()."""
        return self._three_way(self.tokenize_chunks(prompt_text, images, add_special))

    def tokenize_chunks(
        self, prompt_text: str, images: List[bytes], add_special: bool
    ) -> List[Any]:
        """mtmd_tokenize the marker-bearing text against the images: text
        token lists and MediaChunks in order (the caller frees the chunks)."""
        assert self._ctx is not None, "ensure() first"
        from ouro_llama.mtmd import CHUNK_IMAGE, CHUNK_TEXT

        mt = self._ctx
        bitmaps = []
        segments: List[Any] = []
        try:
            for data in images:
                try:
                    bitmaps.append(mt.bitmap(data))
                except Exception as exc:  # noqa: BLE001
                    raise VisionInstallError("bitmap init failed (bad image?)") from exc
            try:
                chunks = mt.tokenize(
                    prompt_text,
                    bitmaps,
                    add_special=bool(add_special),
                    parse_special=True,
                )
            except Exception as exc:  # noqa: BLE001
                raise VisionInstallError(f"mtmd_tokenize failed: {exc}") from exc
            try:
                for ch in chunks:
                    ctype = ch.type
                    if ctype == CHUNK_TEXT:
                        segments.append(ch.text_tokens())
                    elif ctype == CHUNK_IMAGE:
                        non_causal = mt.use_non_causal(ch)
                        segments.append(
                            MediaChunk(
                                ptr=ch.copy(),
                                n_tokens=ch.n_tokens,
                                needs_atomic=non_causal or mt.use_mrope(),
                                non_causal=non_causal,
                            )
                        )
                    else:
                        raise VisionInstallError(f"unsupported chunk type {ctype}")
            finally:
                chunks.free()
        finally:
            for b in bitmaps:
                try:
                    b.free()
                except Exception:  # noqa: BLE001 — never break intake
                    log.exception("bitmap free failed")
        if not segments:
            raise VisionInstallError("tokenize produced no chunks")
        return segments

    @staticmethod
    def _three_way(segments: List[Any]) -> "SplitPrompt":
        """The install-prefix / generation-tail split of tokenized segments."""
        if not segments:
            raise VisionInstallError("tokenize produced no chunks")
        # Split: everything through the LAST media chunk is the install
        # prefix; the trailing text segment is the stream's prompt.
        last_media = max(
            (i for i, s in enumerate(segments) if isinstance(s, MediaChunk)),
            default=-1,
        )
        if last_media < 0:
            raise VisionInstallError("no media chunk in prompt")
        pre = segments[: last_media + 1]
        tail_segs = segments[last_media + 1 :]
        text2: List[int] = []
        for seg in tail_segs:
            if isinstance(seg, MediaChunk):  # unreachable by construction
                seg.free()
                raise VisionInstallError("media after last media chunk")
            text2.extend(seg)
        if not text2:
            for seg in pre:
                if isinstance(seg, MediaChunk):
                    seg.free()
            raise VisionInstallError(
                "prompt has no text after the final image — the generation "
                "head must follow the media marker"
            )
        return SplitPrompt(pre=pre, text2=text2)

    def non_causal(self, chunk: MediaChunk) -> bool:
        """Does this image decode with non-causal attention (Gemma's)? Then
        it must fit one micro-batch. Recorded on the chunk when it was
        tokenized."""
        return bool(chunk.non_causal)

    def encode(self, chunk: MediaChunk, n_embd_inp: int) -> Any:
        """CLIP forward for one media chunk; returns a float32 numpy COPY
        (mtmd scratch is clobbered by the next encode)."""
        with self.lock:
            try:
                return self._ctx.encode(chunk.ptr, n_embd_inp)
            except Exception as exc:  # noqa: BLE001
                raise VisionInstallError(f"mtmd_encode_chunk failed: {exc}") from exc

    @staticmethod
    def _check_fits_ubatch(lctx: Any, chunk: "MediaChunk") -> None:
        """A non-causal image must fit one micro-batch: past n_ubatch llama.cpp
        GGML_ASSERTs and takes the process down (found 2026-12-01 migrating the
        dedicated path: a 962-token gemma table against n_ubatch 512). Refused
        here as an intake error instead -- not a fallback, because the fork's
        handler fallback (gone since 2026-12-11) decoded with the same n_ubatch
        and would have aborted too.
        llama.cpp's own tools cap the projector's image_max_tokens at n_ubatch."""
        if not getattr(chunk, "non_causal", False):
            return
        try:
            n_ubatch = int(lctx.int("n_ubatch"))
        except Exception:  # noqa: BLE001 — unknowable: let llama.cpp decide
            return
        if int(chunk.n_tokens) > n_ubatch:
            from inference.vision_images import ImageIntakeError

            raise ImageIntakeError(
                f"this image needs {int(chunk.n_tokens)} tokens of non-causal attention, "
                f"more than the context's n_ubatch ({n_ubatch}); send a smaller image"
            )

    def decode_image_atomic(
        self,
        lctx: Any,
        chunk: MediaChunk,
        embd: Any,
        n_past: int,
        seq_id: int,
        n_batch: int,
    ) -> int:
        """The atomic helper path (non-causal / M-RoPE models): one call,
        internal batching, returns new_n_past. DECODE-THREAD ONLY."""
        self._check_fits_ubatch(lctx, chunk)
        try:
            return int(
                self._ctx.decode_image_chunk(
                    lctx, chunk.ptr, embd, n_past, seq_id, n_batch
                )
            )
        except Exception as exc:  # noqa: BLE001
            raise VisionInstallError(f"decode_image_chunk failed: {exc}") from exc


class MtmdEncoderPool:
    """K independent mtmd contexts, LEASED one per request: the model's ONE
    pool of projector copies (model.vision_encoders; backend
    ``vision_encoders``).

    WHY A POOL. An encode is a ViT+projector forward writing the mtmd
    context's own output scratch — one context runs one forward at a time,
    and with a single process-wide encoder that made encode the SERIAL
    stage of batched vision. Measured 2026-08-29 (dev/OCR_LANE doc): a
    paddle crop pays a constant 57-73 ms minimum-grid encode (~38% of the
    request), and the batched serving cell held quality but stayed
    throughput-FLAT against the pool because every stream queued on this
    one lock while decode multiplexed underneath. Each pool member costs a
    full projector upload (~1 GB for paddle's mmproj) — VRAM buys encoder
    concurrency and nothing else; KV stays in the contexts. The memory
    governor and the preflight count size × mmproj.

    THE LEASE COVERS tokenize + encode + install, one request at a time
    per member. A media chunk carries its preprocessing from tokenize, so
    creating and encoding it on the SAME context removes every
    cross-context question; the atomic install then reads the leased
    context's flags from the decode thread, which is the same overlap
    (install on ctx concurrent with another encode) production has always
    run. At size 1 this degrades to today's single-encoder behaviour with
    one improvement: split_prompt is now inside the lease, closing the
    previously-unserialized concurrent-tokenize window on a shared ctx. (A
    private vision context, until 2026-12-21, leased for the same window.)

    asyncio-native on purpose: leases are awaited in request coroutines
    (never the decode thread), so a queue.Queue would block the loop.

    CLOSING WAITS FOR EVERY LEASED COPY (aclose, 2026-12-22). Until then a
    model's unload freed the copies at once, under an encode running on one in
    an executor thread (freed memory), and the lease's own return then met a
    queue that was gone. Once closing, a lease (or a request waiting for one)
    is refused with ``refuse()``: the backend's own answer to a request that
    reaches it shut down (LlamaCppBackend.no_engine_error).
    """

    def __init__(
        self,
        mmproj_path: str,
        size: int,  # model.vision_encoders (>= 1)
        refuse: Callable[[], BaseException],
        n_threads: int = 4,
        projector_device: Optional[str] = None,
        use_gpu: bool = True,
        image_max_tokens: Optional[int] = None,
    ) -> None:
        self.size = size
        self._refuse = refuse
        self._closing = False
        self._leased = 0
        self._all_back: Any = (
            None  # asyncio.Event, built in ensure(): set when none is leased
        )
        self._encoders: List[MtmdEncoder] = [
            MtmdEncoder(
                mmproj_path=mmproj_path,
                n_threads=n_threads,
                projector_device=projector_device,
                use_gpu=use_gpu,
                image_max_tokens=image_max_tokens,
            )
            for _ in range(self.size)
        ]
        self._q: Any = None  # asyncio.Queue, built in ensure() (needs a loop)
        self._ensure_lock: Any = None

    @property
    def marker(self) -> str:
        return self._encoders[0].marker

    async def ensure(self, llama_model: Any) -> None:
        """Idempotent lazy init of every member (blocking C loads run in
        the default executor). ~0.5-1 s per member, paid once."""
        import asyncio

        if self._ensure_lock is None:
            self._ensure_lock = asyncio.Lock()
        async with self._ensure_lock:
            if self._q is not None:
                return
            loop = asyncio.get_running_loop()
            for enc in self._encoders:
                await loop.run_in_executor(None, enc.ensure, llama_model)
            q: Any = asyncio.Queue()
            for enc in self._encoders:
                q.put_nowait(enc)
            self._all_back = asyncio.Event()
            self._all_back.set()
            self._q = q
            log.info("👁  vision encoder pool ready: %d projector copies", self.size)

    async def aclose(self, timeout: float = ENCODER_CLOSE_WAIT_S) -> None:
        """Free every member's projector context once no request holds one.

        From the first line no lease is granted (refuse()). An ensure() still
        loading the members finishes first; then every leased copy is waited
        back: its request's encode or install finishes, or fails on the
        engine that shut down first, and the lease returns it. A copy still
        leased after ``timeout`` is NOT freed: this raises, and the model's
        teardown fails (a resident secondary's name is burned, its memory
        possibly orphaned), never frees memory an encode is using."""
        import asyncio

        self._closing = True
        if self._ensure_lock is not None:
            async with self._ensure_lock:
                pass
        if self._all_back is not None:
            try:
                await asyncio.wait_for(self._all_back.wait(), timeout)
            except asyncio.TimeoutError:
                raise RuntimeError(
                    f"{self._leased} projector cop(ies) still leased after "
                    f"{timeout:g} s (an encode or install still running): not freed"
                ) from None
        for enc in self._encoders:
            enc.close()
        self._q = None

    def lease(self):
        """Async context manager yielding one member for the request's
        tokenize+encode+install window. Released on every exit path — a
        leaked lease silently shrinks the pool until vision deadlocks. Once
        the pool is closing, refused with refuse(), whether asked then or
        woken then from a wait for a copy."""
        import contextlib

        if self._closing:
            raise self._refuse()
        assert self._q is not None, "ensure() first"
        q = self._q

        @contextlib.asynccontextmanager
        async def _cm():
            enc = await q.get()
            if self._closing:
                q.put_nowait(enc)
                raise self._refuse()
            self._leased += 1
            self._all_back.clear()
            try:
                yield enc
            finally:
                q.put_nowait(enc)
                self._leased -= 1
                if not self._leased:
                    self._all_back.set()

        return _cm()


@dataclass(frozen=True)
class VisionEffort:
    """ONE resolution of a vision request's effort, read by every site that
    acts on it: the system block (the head), the generation prompt (the gate,
    or the forced content channel), the reply's FSM split and the response's
    served point. Built by
    ``resolve_vision_effort``; never assembled by hand, so no two sites can
    disagree about what a request means.

    ``resolved``: formats.effort's ResolvedEffort (default_effort applied).
    ``think``: the prompt lets the model think, so the reply is split by the
    text path's FSM (content phase only). ``force_content``: a channel family
    asked for no thinking -- the content channel is written into the
    generation prompt, the one way a vision prompt can switch muse off.
    """

    resolved: Any
    think: bool
    force_content: bool

    @property
    def renders_head(self) -> bool:
        """Whether the request's system block must be rendered even with no
        system text: a thinking request, or a non-blank line that is not
        overridden by the forced channel (hunyuan3's `no_think`). A closed
        gate with a blank line (gemma 0) or a forced channel keeps the bare
        no-thinking shape every figure and OCR read has always had."""
        if self.think:
            return True
        return bool((self.resolved.line or "").strip()) and not self.force_content

    @property
    def point(self) -> Optional[int]:
        """The point served, for responses and telemetry: the resolved point's
        ``at`` (the native value inside a range), or 0 when the content channel
        was forced -- the request was served with no thinking, whatever the
        family's lowest point is (muse's 10 thinks)."""
        return 0 if self.force_content else self.resolved.at

    def describe(self) -> str:
        if self.force_content:
            return f"effort {self.resolved.requested} -> 0 (content channel forced)"
        return self.resolved.describe()


def resolve_vision_effort(family: Any, effort: Any = None, model_cfg: Any = None):
    """THE vision resolution (D1, operator 2026-12-04: "ideally we have the
    callers set the effort they expect and leave default_effort the global
    default").

    ``family``: a family name or its FormatSchema. ``effort``: the request's
    int 0-100, None, or an already-built ``VisionEffort`` (passed through, so
    a caller that resolved once hands the SAME object to every site).
    ``model_cfg``: the SERVING model's config block, so a hot secondary
    resolves against its own policy, points and default (None = the active
    config's).

    1. An ABSENT effort is the config's ``default_effort``, exactly as on the
       text path (formats.effort.resolve_effort). Before 2026-12-04 vision
       resolved None at 0 and forced the content channel; the figure and OCR
       readers now ASK for 0 instead of relying on absence.
    2. 0 means NO THINKING WHEREVER THE PATH CAN SWITCH IT OFF. A gate family
       resolves 0 to its off point and the generation prompt closes the gate
       (gemma's pre-closed thought channel), as on text. A CHANNEL family
       (muse, harmony) has no off point -- its 0 resolves to low, which
       thinks -- but the vision path CAN switch it off: it writes the content
       channel into the generation prompt. The same holds for any request the
       resolution itself serves without thinking (policy "off", thinking
       unavailable).
    """
    if isinstance(effort, VisionEffort):
        return effort
    from formats.effort import resolve_effort
    from formats.registry import load_schema

    schema = load_schema(family) if isinstance(family, str) else family
    if model_cfg is not None:
        resolved = resolve_effort(schema, effort, model_cfg=model_cfg)
    else:
        resolved = resolve_effort(schema, effort)  # the active config's
    off = (not resolved.think) or resolved.effort == 0
    th = schema.thinking
    channel = bool(
        th is not None
        and getattr(th, "style", "") == "channel"
        and th.channel_token
        and th.content_channel
    )
    force_content = off and channel
    return VisionEffort(
        resolved=resolved,
        think=bool(resolved.think) and not force_content,
        force_content=force_content,
    )


def render_vision_prompt(
    family: str,
    system_text: str,
    user_text: str,
    marker: str,
    n_images: int,
    effort=None,
    model_cfg: Any = None,
) -> str:
    """Render through the repo's OWN family renderer — the same machinery
    as the text path — rather than the GGUF Jinja template the dedicated
    handler resolves. `user_text` carries `marker` once per image (the
    caller inserts them at part positions). ``effort``: the request's int
    0-100 (None = the config's default_effort), or the ``VisionEffort`` the
    caller already resolved (see resolve_vision_effort). ``model_cfg``: the
    SERVING model's config block, so a hot secondary resolves against its
    own policy and points (None = the active config's)."""
    from formats.registry import load_schema
    from formats.renderer import FormatRenderer

    if user_text.count(marker) != n_images:
        raise VisionInstallError(
            f"marker count {user_text.count(marker)} != images {n_images}"
        )
    schema = load_schema(family)
    r = FormatRenderer(schema)
    parts = []
    # ONE resolution serves the head, the gate and the forced channel.
    vis = resolve_vision_effort(schema, effort, model_cfg)
    resolved = vis.resolved
    # A THINKING REQUEST OPENS THE THINKING CHANNEL (2026-10-02; a named
    # level until 2026-12-04). The resolved point's line rides the family's
    # system block (muse: `Reasoning strength: <level>.` plus the recipients
    # line), and the content channel below is NOT forced, so the model
    # reasons in its own channel and the engine's thinking FSM returns only
    # the answer -- as the text path always has. Forced, a task that needs
    # deliberation (judging a table against its page) deliberated INSIDE the
    # answer: draft verdicts before the real one, and two greedy loops ("The
    # image shows 3.7830? The image shows 3.7830? ...").
    if system_text or vis.renders_head:
        parts.append(r.render_system(persona=system_text, effort=resolved))
    parts.append(r.render_user(user_text))
    gen = r.render_generation_prompt(resolved)
    # FORCE THE CONTENT CHANNEL for channel-thinking families (muse) when the
    # request asks for no thinking (effort 0): the bare generation head lets
    # the model open ` to=self` and spend the whole budget reasoning — the
    # first live batched request leaked exactly that. Reconstructed from the
    # same schema fields
    # vision_text's _channel_heads uses, so the string matches byte for byte.
    # Figure description and transcription are content work.
    th = schema.thinking
    if vis.force_content and not gen.rstrip().endswith(schema.tokens.msg_content):
        gen = gen + f"{th.channel_token}{th.content_channel}{schema.tokens.msg_content}"
    parts.append(gen)
    return "".join(parts)


async def install_multimodal_prefix(
    engine: Any,
    encoder: MtmdEncoder,
    slot: Any,
    split: SplitPrompt,
    n_embd_inp: int,
    n_batch: int,
) -> None:
    """Install text1 + image chunks onto the seat via engine control ops.

    Encode runs on THIS (event-loop-adjacent) thread pool under the
    encoder lock; only the decodes enter control ops. Positions are
    verified after every image: for the embd path new position MUST equal
    old + chunk tokens (guaranteed — we assign positions ourselves); the
    atomic path takes mtmd's new n_past as the position and books an M-RoPE
    image's cells beyond its positions as cell debt and its cell-less
    positions as a media gap (BatchedEngine.eval_image_on_slot)."""
    import asyncio

    loop = asyncio.get_running_loop()

    def _preflight():
        # SEAT/KV AGREEMENT GUARD (2026-08-26 19:15 incident): two installs
        # hit a seq holding 2,784 stale KV positions while slot.n_tokens
        # said 0 — llama_decode refused ("positions must be consecutive")
        # and the requests fell back to the pool. Root cause not yet
        # pinned (prepare_seat rm-alls on acquire, so SOMETHING re-
        # populated or never cleared the seq); this guard closes the
        # whole class: verify the seq's KV agrees with the slot before
        # writing row one, scrub loudly if not.
        ctx = engine._llama._ctx
        mx = ctx.memory_seq_pos_max(slot.seq)
        expect = slot.kv_end()
        if mx != expect:
            # A LIVE OCCUPANT IS NOT STALE KV (2026-10-10, the seq-6
            # incident): on a seat that was issued twice, the "stale" cells
            # are another request's prompt mid-decode -- scrubbing them
            # wiped a live 18,894-token stream. The engine's registry is
            # the truth on this (decode) thread: refuse the install, and the
            # request retries on a clean seat.
            from inference.batched_engine import StreamPhase

            done = StreamPhase.DONE
            occupant = next(
                (
                    s
                    for s in getattr(engine, "_streams", {}).values()
                    if s.slot is slot and s.phase is not done
                ),
                None,
            ) or next(
                (r for r in getattr(engine, "_waiting", ()) if r.slot is slot),
                None,
            )
            if occupant is not None:
                raise VisionInstallError(
                    f"seat seq {slot.seq} holds a live occupant "
                    f"({getattr(occupant, 'stream_id', None) or getattr(occupant, 'request_id', 'queued')}) "
                    f"with KV to {mx} -- refusing the install (the seat was "
                    "issued twice); retry on a clean seat"
                )
            log.warning(
                "vision install preflight: seq %d KV pos_max=%d but slot "
                "expects %d — scrubbing stale KV (see 2026-08-26 19:15 "
                "race in dev/BATCHED_VISION doc)",
                slot.seq,
                mx,
                expect,
            )
            engine.empty_seat(slot)

    await asyncio.wrap_future(engine.control(_preflight))
    for seg in split.pre:
        if isinstance(seg, MediaChunk):
            embd = await loop.run_in_executor(None, encoder.encode, seg, n_embd_inp)
            if seg.needs_atomic:

                def _atomic(seg=seg, embd=embd):
                    engine.eval_image_on_slot(
                        slot,
                        seg.n_tokens,
                        lambda pos: encoder.decode_image_atomic(
                            engine._llama._ctx, seg, embd, pos, slot.seq, n_batch
                        ),
                    )

                await asyncio.wrap_future(engine.control(_atomic))
            else:
                await asyncio.wrap_future(
                    engine.control(
                        lambda seg=seg, embd=embd: engine.eval_embd_on_slot(
                            slot, embd, seg.n_tokens, n_embd_inp
                        )
                    )
                )
        else:
            toks = list(seg)
            for i in range(0, len(toks), n_batch):
                part = toks[i : i + n_batch]
                await asyncio.wrap_future(
                    engine.control(
                        lambda part=part: engine.eval_tokens_on_slot(slot, part)
                    )
                )
