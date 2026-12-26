"""Model, Context and Batch over the ouro_llama shim. Semantics follow the llama-cpp-python fork's _internals where
LLMVP relies on them (decode's 0 / 1 / abort / fatal, tokenize's retry, the batch's capacity and seq-id checks), so
call sites move over without changing behaviour; options are typed key/value settings, and an unknown one raises.
"""

from __future__ import annotations

import ctypes
import json
from ctypes import c_bool, c_double, c_float, c_int32, c_uint8
from typing import Callable, Mapping, Sequence

from ._lib import (
    ERR_BAD_VALUE,
    ERR_FULL,
    ERR_UNKNOWN_KEY,
    ERR_UNSUPPORTED,
    OuroError,
    SplitLoadRefused,
    UnknownOption,
    UnsupportedOption,
    loaded,
)

MODEL, CONTEXT = 0, 1


class DecodeAbort(RuntimeError):
    """llama_decode returned 2: the abort callback stopped it (finished micro-batches may stay in memory)."""


class DecodeError(RuntimeError):
    """llama_decode or llama_encode returned a negative code; ``rc`` is that code."""

    def __init__(self, message: str, rc: int) -> None:
        super().__init__(message)
        self.rc = rc


#: DecodeError.rc when a split model's member is lost (the tree's LLAMA_DECODE_MEMBER_LOST; capability moe_split):
#: terminal for the model, every later decode returns it. The context is sound; Model.split_report() says why.
DECODE_MEMBER_LOST = -4

_DECODE_ERRORS = {
    -1: "Invalid input batch (e.g. n_tokens == 0 or exceeding capacity)",
    -2: "Could not allocate space for the compute graph (VRAM exhausted)",
    -3: "Graph computation failed internally",
    DECODE_MEMBER_LOST: "A split member did not answer; it is lost for the life of this model",
}


def _b(s: str | bytes) -> bytes:
    return s if isinstance(s, bytes) else s.encode()


class _Params:
    """An ouro_params handle filled from a mapping; raises on an unknown, unsupported or ill-typed option."""

    def __init__(
        self,
        kind: int,
        options: Mapping[str, object] | None,
        kv_overrides: Mapping[str, object] | None = None,
    ):
        self.b = loaded()
        lib = self.b.lib
        self.h = lib.ouro_params_new(kind)
        if not self.h:
            raise OuroError(self.b.last_error())
        try:
            for key, val in (options or {}).items():
                if val is None:
                    continue
                k = _b(key)
                if isinstance(val, bool):
                    rc = lib.ouro_params_set_bool(self.h, k, val)
                elif isinstance(val, int):
                    rc = lib.ouro_params_set_int(self.h, k, val)
                elif isinstance(val, float):
                    rc = lib.ouro_params_set_float(self.h, k, val)
                elif isinstance(val, (str, bytes)):
                    rc = lib.ouro_params_set_str(self.h, k, _b(val))
                elif isinstance(val, (list, tuple)):
                    arr = (c_float * len(val))(*[float(x) for x in val])
                    rc = lib.ouro_params_set_floats(self.h, k, arr, len(val))
                else:
                    raise TypeError(
                        f"option {key}: unsupported value type {type(val).__name__}"
                    )
                self._check(rc)
            for key, val in (kv_overrides or {}).items():
                if isinstance(val, bool):
                    rc = lib.ouro_params_add_kv_override(
                        self.h, _b(key), 2, int(val), 0.0, None
                    )
                elif isinstance(val, int):
                    rc = lib.ouro_params_add_kv_override(
                        self.h, _b(key), 0, val, 0.0, None
                    )
                elif isinstance(val, float):
                    rc = lib.ouro_params_add_kv_override(
                        self.h, _b(key), 1, 0, val, None
                    )
                else:
                    rc = lib.ouro_params_add_kv_override(
                        self.h, _b(key), 3, 0, 0.0, _b(str(val))
                    )
                self._check(rc)
        except BaseException:
            self.close()
            raise

    def _check(self, rc: int) -> None:
        if rc == 0:
            return
        msg = self.b.last_error()
        if rc == ERR_UNKNOWN_KEY:
            raise UnknownOption(msg)
        if rc == ERR_UNSUPPORTED:
            raise UnsupportedOption(msg)
        if rc == ERR_BAD_VALUE:
            raise ValueError(msg)
        raise OuroError(msg)

    def close(self) -> None:
        if getattr(self, "h", None):
            self.b.lib.ouro_params_free(self.h)
            self.h = None


class Model:
    """A loaded model. Options: n_gpu_layers, split_mode, tensor_split, main_gpu, use_mmap, use_mlock, load_mode,
    vocab_only, check_tensors, moe_stream_* (streaming bundles) ... (`Bundle.option_keys(0)` lists this tree's).
    """

    def __init__(
        self,
        path: str,
        options: Mapping[str, object] | None = None,
        kv_overrides: Mapping[str, object] | None = None,
    ):
        self.b = loaded()
        self.lib = self.b.lib
        self.path = path
        p = _Params(MODEL, options, kv_overrides)
        try:
            self.h = self.lib.ouro_model_load(_b(path), p.h)
        finally:
            p.close()
        if not self.h:
            why = (
                (self.lib.ouro_split_load_error() or b"").decode(errors="replace")
                if self.b.has("moe_split")
                else ""
            )
            if why:
                raise SplitLoadRefused(why)
            raise OuroError(self.b.last_error() or f"failed to load {path}")
        self.n_vocab = self.int("n_vocab")

    def close(self) -> None:
        if getattr(self, "h", None):
            self.lib.ouro_model_free(self.h)
            self.h = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    @property
    def raw(self) -> int:
        return self.lib.ouro_model_raw(self.h)

    def int(self, key: str) -> int:
        ok = c_bool(False)
        v = self.lib.ouro_model_int(self.h, _b(key), ctypes.byref(ok))
        if not ok.value:
            raise UnsupportedOption(self.b.last_error())
        return int(v)

    def flag(self, key: str) -> bool:
        return bool(self.lib.ouro_model_flag(self.h, _b(key)))

    # ---- a streamed model's routing lean (OURO_CAP_MOE_STREAM_LEAN; only on a bundle that has it) -----------------

    def moe_stream_set_lean(self, lean: float) -> None:
        """The routing lean from the next decode on, in logits (math.inf: resident only), for every sequence. Between
        two decodes, on the thread that decodes."""
        if not self.lib.ouro_moe_stream_set_lean(self.h, lean):
            raise ValueError(f"the loader does not take a routing lean of {lean!r}")

    def moe_stream_counters(self) -> dict:
        """The leans in force and the loader's counters since the load (the tree's llama_moe_stream::counters)."""
        return json.loads(self.lib.ouro_moe_stream_counters(self.h).decode())

    def moe_stream_option(self, name: str, value: int) -> None:
        """A switch of the loader changed between two decodes, for a measurement's arms in one load (the tree's
        llama_moe_stream_option names them; OURO_CAP_MOE_STREAM_OPTION; only on a bundle that has it). Nothing served uses it.
        """
        if not self.lib.ouro_moe_stream_option(self.h, _b(name), value):
            raise ValueError(f"the loader does not take the option {name!r} = {value}")

    # ---- a model split across machines (OURO_CAP_MOE_SPLIT; only on a bundle that has it) -------------------------

    def split_lost(self) -> bool:
        """Whether the model's split member is lost: an atomic read. False for a model without a split."""
        return bool(self.lib.ouro_split_lost(self.h))

    def split_report(self) -> dict:
        """The split's state, failure and counters (the tree's llama_moe_split::report); {} without a split."""
        return json.loads(self.lib.ouro_split_report(self.h).decode())

    def split_follow_start(self, seq_id: int) -> None:
        """Sequence ``seq_id`` starts from the placement's set at its next decode (OURO_CAP_MOE_SPLIT_FOLLOW; any
        thread, no I/O): for a new session on a seat whose KV is forked, which the tree cannot tell from the last one.
        """
        self.lib.ouro_split_follow_start(self.h, seq_id)

    def special(self, name: str) -> int:
        return int(self.lib.ouro_vocab_special(self.h, _b(name)))

    def token_is_eog(self, t: int) -> bool:
        return bool(self.lib.ouro_token_is_eog(self.h, t))

    def token_text(self, t: int) -> bytes:
        return self.lib.ouro_token_text(self.h, t) or b""

    def desc(self) -> str:
        buf = ctypes.create_string_buffer(512)
        self.lib.ouro_model_desc(self.h, buf, 512)
        return buf.value.decode(errors="replace")

    def size(self) -> int:
        return int(self.lib.ouro_model_size(self.h))

    def n_params(self) -> int:
        return int(self.lib.ouro_model_n_params(self.h))

    def metadata(self) -> dict[str, str]:
        out = {}
        n = self.lib.ouro_model_meta_count(self.h)
        for i in range(n):
            out[self._str(self.lib.ouro_model_meta_key, i)] = self._str(
                self.lib.ouro_model_meta_val, i
            )
        return out

    def _str(self, fn: Callable, arg) -> str:
        size = 256
        while True:
            buf = ctypes.create_string_buffer(size)
            n = fn(self.h, arg, buf, size)
            if n < 0:
                return ""
            if n < size:
                return buf.value.decode(errors="replace")
            size = n + 1

    def chat_template(self, name: str | None = None) -> str | None:
        t = self.lib.ouro_model_chat_template(self.h, _b(name) if name else None)
        return t.decode(errors="replace") if t else None

    def target_layer_ids(self) -> list[int]:
        n = self.lib.ouro_model_target_layer_ids(self.h, None, 0)
        if n < 0:
            raise UnsupportedOption(self.b.last_error())
        arr = (c_int32 * max(n, 1))()
        self.lib.ouro_model_target_layer_ids(self.h, arr, n)
        return list(arr[:n])

    # the fork's tokenize(text, add_bos, special): one retry at the size llama.cpp asks for
    def tokenize(
        self, text: bytes | str, add_special: bool = True, parse_special: bool = False
    ) -> list[int]:
        text = _b(text)
        n_alloc = len(text) + 2
        toks = (c_int32 * n_alloc)()
        n = self.lib.ouro_tokenize(
            self.h, text, len(text), toks, n_alloc, add_special, parse_special
        )
        if n < 0:
            n_alloc = -n
            toks = (c_int32 * n_alloc)()
            n = self.lib.ouro_tokenize(
                self.h, text, len(text), toks, n_alloc, add_special, parse_special
            )
            if n < 0:
                raise RuntimeError(f"Failed to tokenize: n_tokens={n}")
        return list(toks[:n])

    def token_to_piece(
        self, token: int, special: bool = False, lstrip: int = 0
    ) -> bytes:
        size = 32
        buf = (ctypes.c_char * size)()
        n = self.lib.ouro_token_to_piece(self.h, token, buf, size, lstrip, special)
        if n < 0:
            size = -n
            buf = (ctypes.c_char * size)()
            n = self.lib.ouro_token_to_piece(self.h, token, buf, size, lstrip, special)
            if n < 0:
                raise RuntimeError(f"Failed to get piece for token {token}")
        return bytes(buf[:n])

    def detokenize(
        self, tokens: Sequence[int], special: bool = False, remove_special: bool = False
    ) -> bytes:
        if not tokens:
            return b""
        arr = (c_int32 * len(tokens))(*tokens)
        size = max(64, len(tokens) * 5 + 32)
        buf = (ctypes.c_char * size)()
        n = self.lib.ouro_detokenize(
            self.h, arr, len(tokens), buf, size, remove_special, special
        )
        if n < 0:
            size = -n
            buf = (ctypes.c_char * size)()
            n = self.lib.ouro_detokenize(
                self.h, arr, len(tokens), buf, size, remove_special, special
            )
            if n < 0:
                raise RuntimeError("Failed to detokenize")
        return bytes(buf[:n])


class Batch:
    """A token batch (embd = 0) or an embedding batch (embd > 0; n_pos_per_token 4 for M-RoPE)."""

    def __init__(
        self, n_tokens: int, embd: int = 0, n_seq_max: int = 1, n_pos_per_token: int = 1
    ):
        if n_tokens <= 0:
            raise ValueError(f"Batch: n_tokens must be positive, got {n_tokens}")
        if embd < 0:
            raise ValueError(f"Batch: embd must be non-negative, got {embd}")
        if n_seq_max <= 0:
            raise ValueError(f"Batch: n_seq_max must be positive, got {n_seq_max}")
        self.b = loaded()
        self.lib = self.b.lib
        self.h = self.lib.ouro_batch_new(n_tokens, embd, n_seq_max, n_pos_per_token)
        if not self.h:
            raise OuroError(self.b.last_error())
        self.n_tokens_capacity = n_tokens
        self.embd = embd
        self.n_seq_max = n_seq_max
        self._seq_cache: dict[tuple, ctypes.Array] = {}

    def close(self) -> None:
        if getattr(self, "h", None):
            self.lib.ouro_batch_free(self.h)
            self.h = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def n_tokens(self) -> int:
        return int(self.lib.ouro_batch_n_tokens(self.h)) if self.h else 0

    def capacity(self) -> int:
        return self.n_tokens_capacity

    def space_left(self) -> int:
        return self.n_tokens_capacity - self.n_tokens() if self.h else 0

    def reset(self) -> None:
        if self.h:
            self.lib.ouro_batch_reset(self.h)

    def _seqs(self, seq_ids: Sequence[int], where: str) -> ctypes.Array:
        key = tuple(seq_ids)
        arr = self._seq_cache.get(key)
        if arr is not None:
            return arr
        if not key:
            raise ValueError(f"Batch.{where}: seq_ids must not be empty.")
        if len(key) > self.n_seq_max:
            raise ValueError(
                f"Batch.{where}: token belongs to {len(key)} sequences, n_seq_max={self.n_seq_max}"
            )
        for s in key:
            if not isinstance(s, int) or s < 0 or s >= self.n_seq_max:
                raise ValueError(
                    f"Batch.{where}: seq_id {s!r} outside 0..{self.n_seq_max - 1}"
                )
        arr = (c_int32 * len(key))(*key)
        self._seq_cache[key] = arr
        return arr

    def _rc(self, rc: int, where: str, n: int = 1) -> int:
        if rc == ERR_FULL:
            raise IndexError(
                f"Batch overflow[{where}]: cannot add {n} token(s); space left {self.space_left()}"
            )
        if rc < 0:
            raise OuroError(self.b.last_error())
        return rc

    def add_token(
        self, token: int, pos: int, seq_ids: Sequence[int], logits: bool
    ) -> int:
        seqs = self._seqs(seq_ids, "add_token")
        return self._rc(
            self.lib.ouro_batch_add_token(self.h, token, pos, seqs, len(seqs), logits),
            "add_token",
        )

    def add_sequence(
        self,
        token_array: Sequence[int],
        pos_array: Sequence[int],
        seq_ids: Sequence[int],
        logits_array: Sequence[bool],
    ) -> int:
        n = len(token_array)
        if len(pos_array) != n or len(logits_array) != n:
            raise ValueError(
                f"Batch.add_sequence: length mismatch ({n} tokens, {len(pos_array)} positions, "
                f"{len(logits_array)} logits flags)"
            )
        seqs = self._seqs(seq_ids, "add_sequence")
        toks = (c_int32 * n)(*token_array)
        pos = (c_int32 * n)(*pos_array)
        lg = (c_uint8 * n)(*[1 if x else 0 for x in logits_array])
        return self._rc(
            self.lib.ouro_batch_add_tokens(self.h, toks, pos, n, seqs, len(seqs), lg),
            "add_sequence",
            n,
        )

    def add_embeddings(
        self,
        rows,
        pos_array: Sequence[int],
        seq_ids: Sequence[int],
        logits_array: Sequence[bool] | None = None,
    ) -> int:
        """rows: float32 values of shape (n, embd) (anything numpy takes); pos_array: n positions, or n * 4 for an
        M-RoPE batch in llama.cpp's layout (all rows' first dimension, then the second ...).
        """
        import numpy as np

        a = np.ascontiguousarray(rows, dtype=np.float32).reshape(-1)
        if self.embd == 0 or a.size % self.embd:
            raise ValueError(
                f"Batch.add_embeddings: {a.size} floats is not a whole number of rows of {self.embd}"
            )
        n = a.size // self.embd
        ptr = a.ctypes.data_as(ctypes.POINTER(c_float))
        seqs = self._seqs(seq_ids, "add_embeddings")
        pos = (c_int32 * len(pos_array))(*pos_array)
        lg = (
            None
            if logits_array is None
            else (c_uint8 * n)(*[1 if x else 0 for x in logits_array])
        )
        return self._rc(
            self.lib.ouro_batch_add_embd(self.h, ptr, pos, n, seqs, len(seqs), lg),
            "add_embeddings",
            n,
        )

    def set_logits(self, i: int, v: bool) -> None:
        self._rc(self.lib.ouro_batch_set_logits(self.h, i, v), "set_logits")

    def pos(self, i: int) -> int:
        return int(self.lib.ouro_batch_pos(self.h, i))

    def token(self, i: int) -> int:
        return int(self.lib.ouro_batch_token(self.h, i))

    def rows(self):
        """(positions, per-entry sequence counts, sequence ids [n, n_seq_max]) of every entry, as numpy arrays."""
        import numpy as np

        n = self.n_tokens()
        pos = np.zeros(n, dtype=np.int32)
        n_seq = np.zeros(n, dtype=np.int32)
        seqs = np.zeros((n, self.n_seq_max), dtype=np.int32)
        if n:
            p = ctypes.POINTER(c_int32)
            self.lib.ouro_batch_rows(
                self.h,
                pos.ctypes.data_as(p),
                n_seq.ctypes.data_as(p),
                seqs.ctypes.data_as(p),
            )
        return pos, n_seq, seqs


class Context:
    """A context on a Model. Options: n_ctx, n_batch, n_ubatch, n_seq_max, flash_attn (auto|on|off), type_k, type_v,
    swa_full, kv_unified, offload_kqv, embeddings ... (`Bundle.option_keys(1)` lists this tree's).

    `other` links this context to another (a DFlash / MTP drafter reading its target); the other context must
    outlive this one.
    """

    def __init__(
        self,
        model: Model,
        options: Mapping[str, object] | None = None,
        other: "Context | None" = None,
    ):
        self.b = loaded()
        self.lib = self.b.lib
        self.model = model
        self.other = other
        p = _Params(CONTEXT, options)
        try:
            if other is not None:
                p._check(self.lib.ouro_params_set_ctx_other(p.h, other.h))
            self.h = self.lib.ouro_context_new(model.h, p.h)
        finally:
            p.close()
        if not self.h:
            raise OuroError(self.b.last_error() or "failed to create the context")
        self.n_vocab = model.n_vocab

    def close(self) -> None:
        if getattr(self, "h", None):
            self.lib.ouro_context_free(self.h)
            self.h = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    @property
    def raw(self) -> int:
        return self.lib.ouro_context_raw(self.h)

    def int(self, key: str) -> int:
        ok = c_bool(False)
        v = self.lib.ouro_context_int(self.h, _b(key), ctypes.byref(ok))
        if not ok.value:
            raise UnsupportedOption(self.b.last_error())
        return int(v)

    def n_ctx(self) -> int:
        return self.int("n_ctx")

    # ---- decode -------------------------------------------------------------------------------------------------

    def decode(self, batch: Batch) -> int:
        """0 ok; 1 no KV slot (recoverable); raises DecodeAbort on 2 and DecodeError on < 0."""
        rc = self.lib.ouro_decode(self.h, batch.h)
        if rc in (0, 1):
            return rc
        if rc == 2:
            raise DecodeAbort("llama_decode aborted by user callback")
        raise DecodeError(
            f"llama_decode failed (code {rc}): {_DECODE_ERRORS.get(rc, 'Unknown fatal internal error')}",
            rc,
        )

    def encode(self, batch: Batch) -> int:
        rc = self.lib.ouro_encode(self.h, batch.h)
        if rc < 0:
            raise DecodeError(f"llama_encode failed (code {rc})", rc)
        return rc

    def synchronize(self) -> None:
        self.lib.ouro_synchronize(self.h)

    def set_causal_attn(self, v: bool) -> None:
        self.lib.ouro_set_causal_attn(self.h, v)

    def get_logits_ith(self, i: int):
        p = self.lib.ouro_get_logits_ith(self.h, i)
        if not p:
            raise RuntimeError(f"Context.get_logits_ith: invalid logits index {i}")
        return p

    def logits_ith(self, i: int):
        """Row i as a numpy view of n_vocab floats (valid until the next decode)."""
        import numpy as np

        return np.ctypeslib.as_array(self.get_logits_ith(i), shape=(self.n_vocab,))

    # ---- DFlash / MTP hooks (OURO_CAP_LLAMA_EXT) -----------------------------------------------------------------

    def set_embeddings_layer_inp(self, layer: int, value: bool) -> None:
        if self.lib.ouro_set_embeddings_layer_inp(self.h, layer, value) != 0:
            raise UnsupportedOption(self.b.last_error())

    def set_embeddings_nextn(self, value: bool, masked: bool) -> None:
        if self.lib.ouro_set_embeddings_nextn(self.h, value, masked) != 0:
            raise UnsupportedOption(self.b.last_error())

    def get_embeddings_layer_inp(self, layer: int):
        return self.lib.ouro_get_embeddings_layer_inp(self.h, layer)

    def get_embeddings_nextn(self):
        return self.lib.ouro_get_embeddings_nextn(self.h)

    # ---- memory -------------------------------------------------------------------------------------------------

    def memory_clear(self, data: bool = True) -> None:
        self.lib.ouro_memory_clear(self.h, data)

    def memory_seq_rm(self, seq_id: int, p0: int, p1: int) -> bool:
        return bool(self.lib.ouro_memory_seq_rm(self.h, seq_id, p0, p1))

    def memory_seq_cp(self, seq_id_src: int, seq_id_dst: int, p0: int, p1: int) -> None:
        self.lib.ouro_memory_seq_cp(self.h, seq_id_src, seq_id_dst, p0, p1)

    def memory_seq_cp_tail_ok(self, seq_id_src: int, seq_id_dst: int, p0: int) -> bool:
        """Whether ``memory_seq_cp(seq_id_src, seq_id_dst, p0, -1)`` with p0 > 0 can run now between two streams
        of a cache (ouro_llama.h, OURO_CAP_SEQ_CP_TAIL). False on a bundle without the capability: its tree
        refuses such a copy."""
        if not self.b.has("seq_cp_tail"):
            return False
        return bool(
            self.lib.ouro_memory_seq_cp_tail_ok(self.h, seq_id_src, seq_id_dst, p0)
        )

    def memory_seq_keep(self, seq_id: int) -> None:
        self.lib.ouro_memory_seq_keep(self.h, seq_id)

    def memory_seq_add(self, seq_id: int, p0: int, p1: int, delta: int) -> None:
        self.lib.ouro_memory_seq_add(self.h, seq_id, p0, p1, delta)

    def memory_seq_div(self, seq_id: int, p0: int, p1: int, d: int) -> None:
        self.lib.ouro_memory_seq_div(self.h, seq_id, p0, p1, d)

    def memory_seq_pos_min(self, seq_id: int) -> int:
        return int(self.lib.ouro_memory_seq_pos_min(self.h, seq_id))

    def memory_seq_pos_max(self, seq_id: int) -> int:
        return int(self.lib.ouro_memory_seq_pos_max(self.h, seq_id))

    def memory_can_shift(self) -> bool:
        return bool(self.lib.ouro_memory_can_shift(self.h))

    # ---- state --------------------------------------------------------------------------------------------------

    def state_size(self) -> int:
        return int(self.lib.ouro_state_size(self.h))

    def state_get(self) -> bytes:
        n = self.state_size()
        buf = (c_uint8 * n)()
        got = self.lib.ouro_state_get(self.h, buf, n)
        return bytes(buf[:got])

    def state_set(self, data: bytes) -> int:
        buf = (c_uint8 * len(data)).from_buffer_copy(data)
        return int(self.lib.ouro_state_set(self.h, buf, len(data)))

    def state_seq_size(self, seq_id: int, flags: int = 0) -> int:
        return int(self.lib.ouro_state_seq_size(self.h, seq_id, flags))

    def state_seq_get(self, seq_id: int, flags: int = 0) -> bytes:
        n = self.state_seq_size(seq_id, flags)
        buf = (c_uint8 * max(n, 1))()
        got = self.lib.ouro_state_seq_get(self.h, buf, n, seq_id, flags)
        return bytes(buf[:got])

    def state_seq_set(self, data: bytes, seq_id: int, flags: int = 0) -> int:
        buf = (
            (c_uint8 * max(len(data), 1)).from_buffer_copy(data)
            if data
            else (c_uint8 * 1)()
        )
        return int(self.lib.ouro_state_seq_set(self.h, buf, len(data), seq_id, flags))

    # ---- performance --------------------------------------------------------------------------------------------

    def perf(self) -> dict[str, float]:
        out = (c_double * 7)()
        n = self.lib.ouro_perf(self.h, out, 7)
        keys = [
            "t_start_ms",
            "t_load_ms",
            "t_p_eval_ms",
            "t_eval_ms",
            "n_p_eval",
            "n_eval",
            "n_reused",
        ]
        return {k: out[i] for i, k in enumerate(keys[: max(n, 0)])}

    def perf_reset(self) -> None:
        self.lib.ouro_perf_reset(self.h)
