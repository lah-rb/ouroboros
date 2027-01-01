"""GGUF sizing, in one place: the header facts LLMVP sizes from, a split model's parts, its weights on disk, the KV
bytes a token costs, the bytes of its routed experts, and the rows of its output head.

Used by the backend's KV preflight and seq-map planning (inference/backends/llama_cpp_backend.py), the memory
governor (core/resident_models.py), the context probe (core/context_probe.py) and ``llmvp.py --gguf-geometry``
(onboarding/gguf_geometry.py), so each of them counts the same parts, the same bytes and the same KV.
"""

from __future__ import annotations

import glob
import math
import os
import re
import struct
from typing import Any, Callable, Mapping, NamedTuple

#: a part of a split model: ``<stem>-NNNNN-of-MMMMM.gguf``
SHARD = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$")

#: the key of a TRUNK, a GGUF whose routed experts are in their pack only (onboarding/single_copy.py): their names
ELIDED_NAMES = "moe_pack.elided.name"

_HEADERS: dict = {}


def _facts(get: Callable[[str], Any]) -> dict:
    arch = get("general.architecture")

    def a(key: str) -> Any:
        return get(f"{arch}.{key}")

    return {
        "architecture": arch,
        "block_count": a("block_count"),
        "context_length": a("context_length"),
        "head_count": a("attention.head_count"),
        "head_count_kv": a("attention.head_count_kv"),
        "key_length": a("attention.key_length"),
        "value_length": a("attention.value_length"),
        "embedding_length": a("embedding_length"),
        "sliding_window": a("attention.sliding_window"),
        "sliding_window_pattern": a("attention.sliding_window_pattern"),
        "key_length_swa": a("attention.key_length_swa"),
        "value_length_swa": a("attention.value_length_swa"),
        "split_count": get("split.count"),
        "expert_count": a("expert_count"),
        # llama.cpp's n_layer() is block_count less these (llama-hparams.cpp)
        "nextn_predict_layers": a("nextn_predict_layers"),
    }


def header(path: str) -> dict:
    """The facts LLMVP sizes ``path`` from (architecture, block_count, context_length, head_count, head_count_kv,
    key_length, value_length, embedding_length, sliding_window, split_count, expert_count; None where the header has no such key),
    read with gguf's GGUFReader once per file (kept while the file's size and mtime stay). Raises what the reader
    raises."""
    st = os.stat(path)
    key = (str(path), st.st_mtime_ns, st.st_size)
    if key not in _HEADERS:
        from gguf import GGUFReader

        reader = GGUFReader(str(path))

        def get(name: str) -> Any:
            f = reader.get_field(name)
            return f.contents() if f is not None else None

        _HEADERS[key] = _facts(get)
    return _HEADERS[key]


#: the tensors that can score the vocabulary: the head, and the embedding a tied head reuses
HEAD_TENSORS = ("output.weight", "token_embd.weight")

_HEADS: dict = {}


def head(path: str) -> tuple:
    """(the header's scalar keys, ``{name: rows}`` for each of HEAD_TENSORS the model has) for ``path``, every part of
    a split model read; rows are the tensor's second dimension, the vocabulary it scores (a DFlash drafter that
    borrows its target's head has neither). Read with onboarding/gguf_geometry.py's parser, a few tenths of a second
    where GGUFReader takes seconds, and kept while the file's size and mtime stay; arrays (the vocabulary) are not
    kept. Raises what the reader raises."""
    st = os.stat(path)
    key = (str(path), st.st_mtime_ns, st.st_size)
    if key not in _HEADS:
        from onboarding.gguf_geometry import read_dims

        keys: dict = {}
        rows: dict = {}
        for part in split_parts(path):
            kv, tensors = read_dims(part)
            if "general.architecture" in kv and "general.architecture" not in keys:
                keys = {k: v for k, v in kv.items() if not isinstance(v, list)}
            rows.update(
                {
                    name: int(dims[1])
                    for name, _, dims in tensors
                    if name in HEAD_TENSORS
                }
            )
        _HEADS[key] = (keys, rows)
    keys, rows = _HEADS[key]
    return dict(keys), dict(rows)


def header_from_kv(kv: Mapping[str, Any]) -> dict:
    """The same facts from a header already read into a key -> value mapping (onboarding/gguf_geometry.py's)."""
    return _facts(kv.get)


def kv_bytes_from_header(
    n_ctx: int, kvh_per_layer: list, key_len: int, value_len: int
) -> int:
    """Full-KV (swa_full) byte cost for ``n_ctx`` cells from GGUF header facts: Σ_layers kv_heads_i × (key_len +
    value_len) × 2 bytes (f16 K+V) × n_ctx. Validated against measurement 2026-07-24: gpt-oss 72KB/tok (predicted
    wired to within ~3GB at every ladder rung), gemma-4 1.68MB/tok (451GB @262k — reboot #3's arithmetic).
    """
    per_tok = sum(int(h) * (int(key_len) + int(value_len)) * 2 for h in kvh_per_layer)
    return per_tok * int(n_ctx)


def kv_bytes_per_token(facts: Mapping[str, Any]) -> int:
    """KV bytes one cell costs with every layer's cache at full size (swa_full), from ``header`` facts, by
    kv_bytes_from_header. head_count_kv defaults to head_count (one number: every layer's), value_length to
    key_length, and both lengths to embedding_length / head_count when the header names no key_length (as llama.cpp
    reads them). 0 when the header lacks the facts."""
    layers = int(facts.get("block_count") or 0)
    n_head = facts.get("head_count")
    n_kv_head = facts.get("head_count_kv")
    if n_kv_head is None:
        n_kv_head = n_head
    key_len = facts.get("key_length")
    value_len = facts.get("value_length") or key_len
    if key_len is None:
        embd = facts.get("embedding_length")
        if not (isinstance(n_head, int) and n_head and embd):
            return 0
        key_len = value_len = int(embd) // n_head
    if isinstance(n_kv_head, (list, tuple)):
        kvh = [int(h) for h in n_kv_head]
    elif n_kv_head:
        kvh = [int(n_kv_head)] * layers
    else:
        return 0
    if not kvh or not key_len:
        return 0
    return kv_bytes_from_header(1, kvh, int(key_len), int(value_len))


def largest_layer_bytes(facts: Mapping[str, Any]) -> int:
    """K and V of one cell of the largest attention layer, at f16, from ``header`` facts: what llama.cpp's row gather
    reserves for every cell of the pool and every sequence on Metal (the backend's preflight). Read as
    kv_bytes_per_token reads them, but a sliding-window layer by its own lengths where the header states them and says
    which layers those are. 0 when the header lacks the facts."""
    n_head, heads = facts.get("head_count"), facts.get("head_count_kv")
    heads = n_head if heads is None else heads
    layers = int(facts.get("block_count") or 0)
    per_layer = list(heads) if isinstance(heads, (list, tuple)) else [heads] * layers
    key = facts.get("key_length")
    value = facts.get("value_length") or key
    if key is None:
        embd = facts.get("embedding_length")
        if not (isinstance(n_head, int) and n_head and embd):
            return 0
        key = value = int(embd) // n_head
    both = int(key) + int(value)
    pattern = facts.get("sliding_window_pattern")
    swa = both
    if isinstance(pattern, (list, tuple)):
        swa = int(facts.get("key_length_swa") or key)
        swa += int(facts.get("value_length_swa") or value)
    else:
        pattern = []
    return max(
        (
            int(h or 0) * (swa if i < len(pattern) and pattern[i] else both) * 2
            for i, h in enumerate(per_layer)
        ),
        default=0,
    )


def split_parts(path: str, split_count: Any = None) -> list[str]:
    """Every part of the split model ``path`` names (any of its parts), in order; ``[path]`` for a model in one
    file. The count is the header's ``split.count`` when given, else the file name's; a part missing from the
    naming convention falls back to whatever parts of the set the directory holds."""
    m = SHARD.search(str(path))
    if not m:
        return [str(path)]
    try:
        n = int(split_count) if split_count else int(m.group(2))
    except (TypeError, ValueError):
        n = int(m.group(2))
    stem, total = str(path)[: m.start()], m.group(2)
    parts = [f"{stem}-{i:05d}-of-{total}.gguf" for i in range(1, n + 1)]
    if all(os.path.exists(p) for p in parts):
        return parts
    # Naming drifted from the convention: a glob still counts more than one part.
    return sorted(glob.glob(f"{glob.escape(stem)}-*-of-{total}.gguf")) or [str(path)]


def weights_bytes_total(path: str, split_count: Any = None) -> int:
    """Total on-disk weight bytes, summing EVERY part of a split GGUF (split_parts).

    ``os.path.getsize(path)`` sees only the part it was handed, and large models ship split. Step-3.7-Flash
    currently ships as ``...-00001-of-00003.gguf`` at 5MB + 49.4GB + 45.9GB = 95.3GB (unsloth UD-IQ4_XS; the
    retired stepfun quant was ~2.7GB heavier). Measuring part 1 alone would report 5MB against 95.3GB actual, in the
    one calculation whose entire job is refusing an allocation that would hard-reboot the machine.

    A sibling ``mmproj-*.gguf`` (the vision projector — 7.9GB next to Step-3.7, 2.3GB next to gemma-4) is correctly
    EXCLUDED, because it only matches by living in the same directory and not by the part pattern. Anything that
    switches this to a directory glob must re-exclude it by name or it silently adds ~8GB to a budget measured in
    single-digit GB of headroom (the projector is priced where it is loaded: core/resident_models.vision_cost). A
    sibling MODEL is excluded the same way: the context probe once globbed the directory and counted
    DeepSeek-V4-Flash's 10.9GB neighbour as its own weights.

    NOTE this is FILE size, which is an upper bound on resident footprint, not a measurement of it: an MoE under
    mmap pages in only what it routes to. step-3.7 at its verified 138240 ceiling accounts to 146.3GB here against
    a 121.8GB peak RSS. That over-count is safe (it refuses early) but it is why `probe_verified_n_ctx` exists.
    """
    return sum(os.path.getsize(p) for p in split_parts(path, split_count))


def streamed_expert_bytes(path: str, split_count: Any = None) -> int:
    """Bytes of the routed-expert tensors (``*_exps*``) across every part; 0 when unreadable, which keeps the whole
    file counted (the safe direction for a caller that subtracts it)."""
    try:
        from gguf import GGUFReader

        total = 0
        for part in split_parts(path, split_count if split_count else None):
            for t in GGUFReader(part).tensors:
                if "_exps" in t.name:
                    total += int(t.n_bytes)
        return total
    except Exception:  # noqa: BLE001 — sizing must never block a load
        return 0


class Elided(NamedTuple):
    """A tensor a trunk (onboarding/single_copy.py) names and does not hold: its bytes are in its layer's pack file."""

    name: str
    type: int
    dims: tuple  # ggml's order, ne0 first
    offset: int  # in the source GGUF: how the pack knows it
    pack_head: int  # names the pack file

    @property
    def n_bytes(self) -> int:
        from gguf.constants import GGML_QUANT_SIZES

        per, size = GGML_QUANT_SIZES[self.type]
        return math.prod(self.dims) // per * size


def elided(kv: Mapping[str, Any]) -> list[Elided]:
    """What a part's header keys say of the tensors it does not hold; [] for an ordinary part."""
    key = ELIDED_NAMES.removesuffix("name")
    names = kv.get(ELIDED_NAMES, [])
    ne = [int(d) for d in kv.get(f"{key}ne", [])]
    rows = zip(
        names,
        kv.get(f"{key}type", []),
        kv.get(f"{key}offset", []),
        kv.get(f"{key}pack_head", []),
    )
    # four dimensions a tensor; an expert tensor has three
    return [
        Elided(str(n), int(t), tuple(ne[4 * i : 4 * i + 3]), int(at), int(head))
        for i, (n, t, at, head) in enumerate(rows)
    ]


class ExpertGeometry(NamedTuple):
    """A mixture-of-experts model's routed experts: how many a layer has, how many a token uses, and what one weighs in
    each layer that has them (``{block: bytes}``), the types its weights have, whether they have biases, and the model's
    layers.
    """

    n_expert: int
    n_used: int
    layer_bytes: dict
    types: frozenset = frozenset()
    biases: bool = False
    blocks: int = 0


EXPERT_TENSOR = re.compile(r"^blk\.(\d+)\.\w*_exps\.\w+$")
_EXPERTS: dict = {}


def expert_geometry(path: str) -> ExpertGeometry:
    """The routed experts of ``path``, a trunk's too, every part of a split model read, headers only (kept while the first part's size and
    mtime stay). No layer when the model has none in its parts. Raises what the reader raises, and ValueError for a
    tensor that is not a whole number of experts."""
    from gguf.constants import GGML_QUANT_SIZES, GGMLQuantizationType

    from onboarding.gguf_geometry import read_dims

    st = os.stat(path)
    key = (str(path), st.st_mtime_ns, st.st_size)
    if key not in _EXPERTS:
        keys: dict = {}
        rows: list = []
        for part in split_parts(path):
            kv, tensors = read_dims(part)
            if "general.architecture" in kv and not keys:
                keys = kv
            rows += tensors
            rows += [(t.name, t.type, t.dims) for t in elided(kv)]
        arch = keys.get("general.architecture")
        n_expert = int(keys.get(f"{arch}.expert_count") or 0)
        layers: dict = {}
        types: set = set()
        biases = False
        for name, ttype, dims in rows:
            m = EXPERT_TENSOR.match(name)
            if not m:
                continue
            per, size = GGML_QUANT_SIZES[ttype]
            n_bytes = math.prod(dims) // per * size
            if not n_expert or dims[-1] != n_expert or n_bytes % n_expert:
                raise ValueError(
                    f"{name}: dimensions {list(dims)} are not {n_expert} experts"
                )
            if name.endswith(".bias"):
                biases = True
            else:
                types.add(GGMLQuantizationType(ttype).name)
            il = int(m[1])
            layers[il] = layers.get(il, 0) + n_bytes // n_expert
        used = int(keys.get(f"{arch}.expert_used_count") or 0)
        _EXPERTS[key] = ExpertGeometry(
            n_expert,
            used,
            layers,
            frozenset(types),
            biases,
            int(keys.get(f"{arch}.block_count") or 0),
        )
    return _EXPERTS[key]


def trunk_part(path: str) -> str | None:
    """The first part of ``path`` that is a trunk's (its experts are in their pack only: ELIDED_NAMES); None for an
    ordinary model, and for a file this header reader cannot read, which the loader then refuses itself.
    """
    from onboarding.gguf_geometry import read_kv

    try:
        return next((p for p in split_parts(path) if ELIDED_NAMES in read_kv(p)), None)
    except (OSError, ValueError, struct.error):
        return None
