"""Batched vision: multimodal prefixes installed into the shared text engine.

The dedicated vision path holds one private single-seq context per request
and pays a ~1.2 GiB compute buffer per context — a second context does not
fit a 24 GB card (three ggml aborts, 2026-08-26), so vision throughput was
pinned to one stream. This module is the other half of the answer the
batched TEXT engine already gave: many sequences, one context, shared
weight reads.

The pipeline (probe-verified 2026-08-26, probe_vision_kv_integrity.py —
neighbour seqs stay byte-identical through an install):

  render (family renderer, NOT the GGUF Jinja the handler uses)
    -> mtmd_tokenize (direct; add_special keyed to THE SEAT, never the
       fork's context-emptiness heuristic, and never through
       _process_mtmd_prompt whose hybrid path clears the whole context)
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

import ctypes
import logging
import os
import threading
from dataclasses import dataclass, field
from typing import Any, List, Optional

log = logging.getLogger(__name__)


def _bitmap_from_buf(M: Any, ctx: Any, buf: Any, n: int) -> Any:
    """mtmd_helper_bitmap_init_from_buf across binding versions: newer
    builds (video support, the Mac's 2026-10) take a trailing
    mtmd_helper_init_opt, older ones (Linux) stop at `placeholder`. The
    4-argument call raised TypeError on the Mac and sent every private
    vision request to the handler fallback (2026-10-06)."""
    if hasattr(M, "mtmd_helper_init_opt_default"):
        return M.mtmd_helper_bitmap_init_from_buf(
            ctx, buf, n, False, M.mtmd_helper_init_opt_default()
        )
    return M.mtmd_helper_bitmap_init_from_buf(ctx, buf, n, False)


class VisionInstallError(RuntimeError):
    """The batched install could not complete; the caller falls back to
    the dedicated vision-pool path for this request."""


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
            else:
                from llama_cpp import mtmd_cpp as M

                M.mtmd_input_chunk_free(self.ptr)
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
    """Process-wide mtmd context + encode lock.

    The mtmd context binds the MODEL (not a llama_context), so one
    encoder serves every seat of the shared batched context. Encodes are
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
        """Idempotent lazy init. `llama_model` is the fork's LlamaModel
        (weights owner). MTMD_BACKEND_DEVICE is consulted by clip.cpp at
        init via getenv, so the env dance here is per-init placement —
        the same convention the dedicated path uses."""
        if self._ctx is not None:
            return
        with self._init_lock:
            if self._ctx is not None:
                return
            from inference.llama_compat import is_ouro

            self._ouro = is_ouro()
            if self._ouro:
                self._ensure_ouro(llama_model)
                return
            from llama_cpp import mtmd_cpp as M

            params = M.mtmd_context_params_default()
            params.use_gpu = self.use_gpu
            params.print_timings = False
            params.n_threads = self.n_threads
            params.warmup = True
            if self.image_max_tokens and hasattr(params, "image_max_tokens"):
                params.image_max_tokens = int(self.image_max_tokens)
            prev = os.environ.get("MTMD_BACKEND_DEVICE")
            try:
                if self.projector_device and self.use_gpu:
                    os.environ["MTMD_BACKEND_DEVICE"] = str(self.projector_device)
                ctx = M.mtmd_init_from_file(
                    self.mmproj_path.encode(), llama_model.model, params
                )
            finally:
                if self.projector_device and self.use_gpu:
                    if prev is None:
                        os.environ.pop("MTMD_BACKEND_DEVICE", None)
                    else:
                        os.environ["MTMD_BACKEND_DEVICE"] = prev
            if not ctx:
                raise VisionInstallError(
                    f"mtmd_init_from_file failed for {self.mmproj_path}"
                )
            self._ctx = ctx
            self._marker = M.mtmd_default_marker().decode()
            log.info(
                "👁  batched-vision mtmd context ready (projector=%s)",
                self.projector_device or "default",
            )

    def _ensure_ouro(self, llama_model: Any) -> None:
        """ensure() on ouro_llama: the same projector context through ouro_llama.Mtmd."""
        import ouro_llama

        prev = os.environ.get("MTMD_BACKEND_DEVICE")
        try:
            if self.projector_device and self.use_gpu:
                os.environ["MTMD_BACKEND_DEVICE"] = str(self.projector_device)
            ctx = ouro_llama.Mtmd(
                self.mmproj_path,
                llama_model,
                {
                    "use_gpu": bool(self.use_gpu),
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
        finally:
            if self.projector_device and self.use_gpu:
                if prev is None:
                    os.environ.pop("MTMD_BACKEND_DEVICE", None)
                else:
                    os.environ["MTMD_BACKEND_DEVICE"] = prev
        self._ctx = ctx
        self._marker = ctx.marker
        log.info(
            "👁  batched-vision mtmd context ready (projector=%s, ouro_llama)",
            self.projector_device or "default",
        )

    @property
    def marker(self) -> str:
        assert self._marker is not None, "ensure() first"
        return self._marker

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
        token lists and MediaChunks in order (the caller frees the chunks).
        Both bindings."""
        assert self._ctx is not None, "ensure() first"
        if getattr(self, "_ouro", False):
            return self._tokenize_chunks_ouro(prompt_text, images, add_special)
        from llama_cpp import mtmd_cpp as M

        bitmaps = []
        wrappers = []
        try:
            for data in images:
                buf = (ctypes.c_uint8 * len(data)).from_buffer_copy(data)
                w = _bitmap_from_buf(M, self._ctx, buf, len(data))
                if not w.bitmap:
                    raise VisionInstallError("bitmap init failed (bad image?)")
                wrappers.append(w)
                bitmaps.append(w.bitmap)

            chunks = M.mtmd_input_chunks_init()
            it = M.mtmd_input_text()
            enc = prompt_text.encode("utf-8")
            it.text = ctypes.c_char_p(enc)
            it.text_len = len(enc)
            it.add_special = bool(add_special)
            it.parse_special = True
            arr = (M.mtmd_bitmap_p_ctypes * len(bitmaps))(*bitmaps) if bitmaps else None
            rc = M.mtmd_tokenize(self._ctx, chunks, ctypes.byref(it), arr, len(bitmaps))
            if rc != 0:
                raise VisionInstallError(f"mtmd_tokenize rc={rc}")

            segments: List[Any] = []
            n = int(M.mtmd_input_chunks_size(chunks))
            for i in range(n):
                ch = M.mtmd_input_chunks_get(chunks, i)
                ctype = int(M.mtmd_input_chunk_get_type(ch))
                if ctype == 0:  # text
                    cnt = ctypes.c_size_t(0)
                    p = M.mtmd_input_chunk_get_tokens_text(ch, ctypes.byref(cnt))
                    segments.append([int(p[k]) for k in range(int(cnt.value))])
                elif ctype == 1:  # image
                    non_causal = bool(M.mtmd_decode_use_non_causal(self._ctx, ch))
                    needs_atomic = non_causal or bool(
                        M.mtmd_decode_use_mrope(self._ctx)
                    )
                    segments.append(
                        MediaChunk(
                            ptr=M.mtmd_input_chunk_copy(ch),
                            n_tokens=int(M.mtmd_input_chunk_get_n_tokens(ch)),
                            needs_atomic=needs_atomic,
                            non_causal=non_causal,
                        )
                    )
                else:
                    raise VisionInstallError(f"unsupported chunk type {ctype}")
            M.mtmd_input_chunks_free(chunks)
        finally:
            # BITMAPS ARE CALLER-OWNED. tokenize copies what it needs into
            # the chunks; the raw decoded RGB (1-8 MB per figure) stays
            # ours to free — the fork's own handler frees right after
            # tokenize. The first version of this comment claimed mtmd
            # freed them "with the chunks": WRONG, and the resulting leak
            # grew the server's C heap to 46 GB over ~12,900 requests
            # (2026-08-28, characterized via smaps: [heap] 46.4 GB /
            # 776 segments, ~2 GB per 90 min at ~550 figs/h).
            for w in wrappers:
                try:
                    if w.bitmap:
                        M.mtmd_bitmap_free(w.bitmap)
                    if getattr(w, "video_ctx", None):
                        M.mtmd_helper_video_free(w.video_ctx)
                except Exception:  # noqa: BLE001 — never break intake
                    log.exception("bitmap free failed")

        if not segments:
            raise VisionInstallError("tokenize produced no chunks")
        return segments

    @staticmethod
    def _three_way(segments: List[Any]) -> "SplitPrompt":
        """The install-prefix / generation-tail split of tokenized segments (both bindings)."""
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
        tokenized, on either binding."""
        return bool(chunk.non_causal)

    def _tokenize_chunks_ouro(
        self, prompt_text: str, images: List[bytes], add_special: bool
    ) -> List[Any]:
        """tokenize_chunks() on ouro_llama: the same chunks, through ouro_llama.Mtmd."""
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
                    if ctype == 0:  # text
                        segments.append(ch.text_tokens())
                    elif ctype == 1:  # image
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

    def encode(self, chunk: MediaChunk, n_embd_inp: int) -> Any:
        """CLIP forward for one media chunk; returns a float32 numpy COPY
        (mtmd scratch is clobbered by the next encode)."""
        import numpy as np

        if getattr(self, "_ouro", False):
            with self.lock:
                try:
                    return self._ctx.encode(chunk.ptr, n_embd_inp)
                except Exception as exc:  # noqa: BLE001
                    raise VisionInstallError(
                        f"mtmd_encode_chunk failed: {exc}"
                    ) from exc
        from llama_cpp import mtmd_cpp as M

        with self.lock:
            rc = M.mtmd_encode_chunk(self._ctx, chunk.ptr)
            if rc != 0:
                raise VisionInstallError(f"mtmd_encode_chunk rc={rc}")
            src = M.mtmd_get_output_embd(self._ctx)
            return np.ctypeslib.as_array(
                src, shape=(chunk.n_tokens * n_embd_inp,)
            ).copy()

    @staticmethod
    def _check_fits_ubatch(lctx: Any, chunk: "MediaChunk") -> None:
        """A non-causal image must fit one micro-batch: past n_ubatch llama.cpp
        GGML_ASSERTs and takes the process down (found 2026-12-01 migrating the
        dedicated path: a 962-token gemma table against n_ubatch 512). Refused
        here as an intake error instead -- not a fallback, because the fork's
        handler fallback decodes with the same n_ubatch and would abort too.
        llama.cpp's own tools cap the projector's image_max_tokens at n_ubatch."""
        if not getattr(chunk, "non_causal", False):
            return
        try:
            n_ubatch = int(lctx.n_ubatch())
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
        if getattr(self, "_ouro", False):
            try:
                return int(
                    self._ctx.decode_image_chunk(
                        lctx, chunk.ptr, embd, n_past, seq_id, n_batch
                    )
                )
            except Exception as exc:  # noqa: BLE001
                raise VisionInstallError(f"decode_image_chunk failed: {exc}") from exc
        from llama_cpp import mtmd_cpp as M

        newp = ctypes.c_int32(0)
        rc = M.mtmd_helper_decode_image_chunk(
            self._ctx,
            lctx.ctx,
            chunk.ptr,
            embd.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            n_past,
            seq_id,
            n_batch,
            ctypes.byref(newp),
            ctypes.cast(None, M.mtmd_helper_post_decode_callback),
            None,
        )
        if rc != 0:
            raise VisionInstallError(f"decode_image_chunk rc={rc}")
        return int(newp.value)


class MtmdEncoderPool:
    """K independent mtmd contexts, LEASED one per request.

    WHY A POOL. An encode is a ViT+projector forward writing the mtmd
    context's own output scratch — one context runs one forward at a time,
    and with a single process-wide encoder that made encode the SERIAL
    stage of batched vision. Measured 2026-08-29 (dev/OCR_LANE doc): a
    paddle crop pays a constant 57-73 ms minimum-grid encode (~38% of the
    request), and the batched serving cell held quality but stayed
    throughput-FLAT against the pool because every stream queued on this
    one lock while decode multiplexed underneath. Each pool member costs a
    full projector upload (~1 GB for paddle's mmproj) — VRAM buys encoder
    concurrency, the same trade the old per-instance vision pool made, but
    here it buys ONLY the encode stage; KV stays in the one batched
    context. The preflight governor counts size × mmproj.

    THE LEASE COVERS tokenize + encode + install, one request at a time
    per member. A media chunk carries its preprocessing from tokenize, so
    creating and encoding it on the SAME context removes every
    cross-context question; the atomic install then reads the leased
    context's flags from the decode thread, which is the same overlap
    (install on ctx concurrent with another encode) production has always
    run. At size 1 this degrades to today's single-encoder behaviour with
    one improvement: split_prompt is now inside the lease, closing the
    previously-unserialized concurrent-tokenize window on a shared ctx.

    asyncio-native on purpose: leases are awaited in request coroutines
    (never the decode thread), so a queue.Queue would block the loop.
    """

    def __init__(
        self,
        mmproj_path: str,
        size: int = 1,
        n_threads: int = 4,
        projector_device: Optional[str] = None,
        use_gpu: bool = True,
        image_max_tokens: Optional[int] = None,
    ) -> None:
        self.size = max(1, int(size or 1))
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
            self._q = q
            log.info(
                "👁  batched-vision encoder pool ready: %d context(s)",
                self.size,
            )

    def lease(self):
        """Async context manager yielding one member for the request's
        tokenize+encode+install window. Released on every exit path — a
        leaked lease silently shrinks the pool until vision deadlocks,
        the same failure shape acquire_vision_instance guards against."""
        import contextlib

        assert self._q is not None, "ensure() first"

        @contextlib.asynccontextmanager
        async def _cm():
            enc = await self._q.get()
            try:
                yield enc
            finally:
                self._q.put_nowait(enc)

        return _cm()


@dataclass(frozen=True)
class VisionEffort:
    """ONE resolution of a vision request's effort, read by every site that
    acts on it: the system block (the head), the generation prompt (the gate,
    or the forced content channel), the reply's FSM split, the pool path's
    injected system message and the response's served point. Built by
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
    th = getattr(schema, "thinking", None)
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
    # first live batched request leaked exactly that. The dedicated pool path
    # never had the problem only because the GGUF template it renders with
    # closes the channel itself. Reconstructed from the same schema fields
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
    old + chunk tokens (guaranteed — we assign positions ourselves); for
    the atomic path a divergence (M-RoPE cell law) raises rather than
    silently corrupting occupancy — such models need the cell-debt
    machinery before they may ride the batched path."""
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
        expect = slot.n_tokens - 1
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
            ctx.memory_seq_rm(slot.seq, 0, -1)
            slot.n_tokens = 0
            slot.input_ids = []
            if getattr(
                slot, "shared_pins", None
            ):  # its cells are gone (SeqSlot.shared_pins)
                slot.cut_shared(0)
            slot.has_media = False
            slot.cell_debt = 0

    await asyncio.wrap_future(engine.control(_preflight))
    for seg in split.pre:
        if isinstance(seg, MediaChunk):
            embd = await loop.run_in_executor(None, encoder.encode, seg, n_embd_inp)
            if seg.needs_atomic:
                before = slot.n_tokens

                def _atomic(seg=seg, embd=embd, before=before):
                    new_past = encoder.decode_image_atomic(
                        engine._llama._ctx,
                        seg,
                        embd,
                        before,
                        slot.seq,
                        n_batch,
                    )
                    # POSITION AUTHORITY IS new_past (the original plan's
                    # R3). Under M-RoPE the chunk's n_tokens CELLS advance
                    # n_past by only max(t,h,w) POSITIONS — paddle: a full
                    # page is 1,240 cells moving n_past by 40. input_ids
                    # stays position-dense (every rollback/purge removes by
                    # position), so it gains exactly `delta` sentinels; the
                    # remaining cells are booked as cell_debt, which
                    # _occupancy adds so admission sees the physical cache.
                    # Muse advances 1:1 (delta == n_tokens): debt 0,
                    # sentinels n_tokens — byte-identical to the previous
                    # behaviour, one code path.
                    delta = new_past - before
                    if delta <= 0 or delta > seg.n_tokens:
                        raise VisionInstallError(
                            f"M-RoPE position law violated: +{seg.n_tokens} "
                            f"cells moved n_past by {delta} (expected "
                            "1..n_tokens) — refusing the install"
                        )
                    # Past the drafter's decode hook too: keep the seat covered
                    # (speculative_dflash.DFlashDrafter.bridge).
                    drafter = getattr(engine._llama._ctx, "_dflash", None)
                    if drafter is not None:
                        drafter.bridge(slot.seq, before, new_past)
                    slot.input_ids.extend([engine.MEDIA_SENTINEL] * delta)
                    slot.cell_debt += seg.n_tokens - delta
                    slot.n_tokens = new_past
                    slot.has_media = True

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
