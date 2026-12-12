"""Multimodal (libmtmd) over the shim: the operations LLMVP's batched vision path uses (inference/vision_batched.py),
with owned objects instead of raw pointers. dev/llama_bindings/PLAN.md, M2.

    mt = Mtmd(mmproj_path, model, {"use_gpu": True, "n_threads": 4, "warmup": True, "print_timings": False})
    chunks = mt.tokenize(prompt_with_markers, [mt.bitmap(png_bytes)], add_special=True)
    for ch in chunks: ...            # Chunk: .type, .text_tokens(), .n_tokens, .n_pos, .copy()
    embd = mt.encode(image_chunk)     # float32 copy, n_tokens * n_embd_inp
    new_past = mt.decode_image_chunk(ctx, image_chunk, embd, n_past, seq, n_batch)
"""

from __future__ import annotations

import ctypes
from ctypes import c_int32, c_size_t, c_uint8, c_void_p
from typing import List, Optional, Sequence

import numpy as np

from ._lib import OuroError, loaded
from .core import _Params

MTMD = 2
CHUNK_TEXT, CHUNK_IMAGE, CHUNK_AUDIO = 0, 1, 2


class Bitmap:
    def __init__(self, lib, h):
        self.lib, self.h = lib, h

    def free(self) -> None:
        if self.h:
            self.lib.ouro_bitmap_free(self.h)
            self.h = None

    def __del__(self):
        try:
            self.free()
        except Exception:
            pass


class Chunk:
    """A chunk: borrowed from its Chunks (owned=False) or an owned copy (owned=True, freed by free())."""

    def __init__(self, lib, h, owned: bool, parent=None):
        self.lib, self.h, self.owned = lib, h, owned
        self._parent = parent  # keeps a borrowed chunk's container alive

    @property
    def type(self) -> int:
        return int(self.lib.ouro_chunk_type(self.h))

    @property
    def n_tokens(self) -> int:
        return int(self.lib.ouro_chunk_n_tokens(self.h))

    @property
    def n_pos(self) -> int:
        return int(self.lib.ouro_chunk_n_pos(self.h))

    def text_tokens(self) -> List[int]:
        n = c_size_t(0)
        p = self.lib.ouro_chunk_text_tokens(self.h, ctypes.byref(n))
        return [int(p[k]) for k in range(int(n.value))] if p else []

    def copy(self) -> "Chunk":
        h = self.lib.ouro_chunk_copy(self.h)
        if not h:
            raise OuroError("chunk copy failed")
        return Chunk(self.lib, h, owned=True)

    def free(self) -> None:
        if self.owned and self.h:
            self.lib.ouro_chunk_free(self.h)
        self.h = None

    def __del__(self):
        try:
            self.free()
        except Exception:
            pass


class Chunks:
    def __init__(self, lib, h):
        self.lib, self.h = lib, h

    def __len__(self) -> int:
        return int(self.lib.ouro_chunks_size(self.h)) if self.h else 0

    def __getitem__(self, i: int) -> Chunk:
        if not 0 <= i < len(self):
            raise IndexError(i)
        return Chunk(
            self.lib, self.lib.ouro_chunks_get(self.h, i), owned=False, parent=self
        )

    def __iter__(self):
        return (self[i] for i in range(len(self)))

    def free(self) -> None:
        if self.h:
            self.lib.ouro_chunks_free(self.h)
            self.h = None

    def __del__(self):
        try:
            self.free()
        except Exception:
            pass


class Mtmd:
    """A projector context bound to a Model. Options: use_gpu, device (the projector's ggml device by name, "CUDA1"
    or "MTL0"; cap mtmd_device), print_timings, n_threads, warmup, flash_attn, image_min_tokens, image_max_tokens,
    batch_max_tokens.
    """

    @staticmethod
    def check_options(options: Optional[dict]) -> None:
        """Raise as Mtmd() would on these options (an unknown or unsupported key, a device this host lacks) without
        loading a projector."""
        if not loaded().has("mtmd"):
            raise OuroError("this bundle was built without libmtmd")
        _Params(MTMD, options).close()

    def __init__(self, mmproj_path: str, model, options: Optional[dict] = None):
        self.b = loaded()
        self.lib = self.b.lib
        if not self.b.has("mtmd"):
            raise OuroError("this bundle was built without libmtmd")
        p = _Params(MTMD, options)
        try:
            self.h = self.lib.ouro_mtmd_init(mmproj_path.encode(), model.h, p.h)
        finally:
            p.close()
        if not self.h:
            raise OuroError(self.b.last_error())
        self.model = model

    def close(self) -> None:
        if getattr(self, "h", None):
            self.lib.ouro_mtmd_free(self.h)
            self.h = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    @property
    def marker(self) -> str:
        return self.lib.ouro_mtmd_default_marker().decode()

    def use_mrope(self) -> bool:
        return bool(self.lib.ouro_mtmd_use_mrope(self.h))

    def use_non_causal(self, chunk: Chunk) -> bool:
        return bool(self.lib.ouro_mtmd_use_non_causal(self.h, chunk.h))

    def bitmap(self, data: bytes) -> Bitmap:
        buf = (c_uint8 * len(data)).from_buffer_copy(data)
        h = self.lib.ouro_mtmd_bitmap_from_buf(self.h, buf, len(data))
        if not h:
            raise OuroError(self.b.last_error() or "bitmap init failed (bad image?)")
        return Bitmap(self.lib, h)

    def tokenize(
        self,
        text: str,
        bitmaps: Sequence[Bitmap],
        add_special: bool,
        parse_special: bool = True,
    ) -> Chunks:
        arr = (c_void_p * max(len(bitmaps), 1))(*[b.h for b in bitmaps])
        rc = c_int32(0)
        h = self.lib.ouro_mtmd_tokenize(
            self.h,
            text.encode("utf-8"),
            add_special,
            parse_special,
            arr,
            len(bitmaps),
            ctypes.byref(rc),
        )
        if not h:
            raise OuroError(f"mtmd_tokenize rc={rc.value}: {self.b.last_error()}")
        return Chunks(self.lib, h)

    def encode(self, chunk: Chunk, n_embd_inp: int) -> np.ndarray:
        """The encoder forward for one media chunk; a float32 COPY of its n_tokens * n_embd_inp outputs."""
        rc = self.lib.ouro_mtmd_encode_chunk(self.h, chunk.h)
        if rc != 0:
            raise OuroError(f"mtmd_encode_chunk rc={rc}")
        src = self.lib.ouro_mtmd_output_embd(self.h)
        return np.ctypeslib.as_array(src, shape=(chunk.n_tokens * n_embd_inp,)).copy()

    def decode_image_chunk(
        self, ctx, chunk: Chunk, embd: np.ndarray, n_past: int, seq: int, n_batch: int
    ) -> int:
        """mtmd's helper decode (non-causal / M-RoPE models): returns the position after the image."""
        e = np.ascontiguousarray(embd, dtype=np.float32)
        newp = c_int32(0)
        rc = self.lib.ouro_mtmd_decode_image_chunk(
            self.h,
            ctx.h,
            chunk.h,
            e.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            n_past,
            seq,
            n_batch,
            ctypes.byref(newp),
        )
        if rc != 0:
            raise OuroError(f"decode_image_chunk rc={rc}")
        return int(newp.value)
