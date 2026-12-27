#!/usr/bin/env python3
"""Which routed experts a member machine holds when a streamed MoE model is split across machines, and the
placement file both machines read (rig + Mac split, rung 1, 2026-12-22; PLAN.md sections 3a, 6 and 11 M2).

    python dev/moe_stream/split/placement.py --model <the GGUF, any part, or its directory> \\
        --log <routing log> [--log <another text's log> ...] --budget-mib 98304 --slots 12 \\
        [--policy misses|uses] [--allocation even|uneven] [--rank-tokens A:B] --out <placement.json>
    python dev/moe_stream/split/placement.py --model <the GGUF> --counts <matrix>.experts.tsv --budget-mib 98304 --allocation uneven --out <placement.json>
    python dev/moe_stream/split/placement.py --verify <placement.json> [--model <the GGUF>]
    python dev/moe_stream/split/placement.py --with-file <placement.json> --file-mib 380000 --out <placement.json>

``--model`` may be a trunk (llmvp.py --single-copy); then ``--pack`` names its pack, from which the fingerprint's part of the experts is decoded.

THE RULE (PLAN.md 3a as corrected on 12-22). What the split saves is a LOAD: the PCIe upload, which a RAM-cache
hit pays as much as a drive read does. So the member holds the most-used experts that are NOT in card slots: each
layer's experts are ranked by their card misses, counted by replaying the routing logs through the loader's own
slot rule (``simulate``: the use counter halved every 64 tokens, ties by least recently used, an empty slot first;
llama-moe-stream.cpp ``pick_victim_locked``) at the config's slot count. ``--policy uses`` ranks by plain uses, for
comparison. ``--allocation even`` gives every layer the same count (the remainder to the layers whose next expert
has the most misses); ``uneven`` takes the budget's worth of (layer, expert) pairs with the most misses across all
layers.

A MODEL WITH NO ROUTING LOG can be ranked from ``--counts``: how often a calibration pass chose each expert (``llama-imatrix`` on the
streaming tree writes ``<matrix>.experts.tsv``: a line a layer, the layer and then its experts' uses). Uses, not misses, so it is a first
placement: on MiMo-V2.6-Pro counts from the workload's own kind of text did what ``--policy uses`` does, counts from a public file 3.94 tok/s where the
misses rule gave 4.64 and no member 2.97, by the replay (RESULTS.md, rung 1h).

NOTHING HERE IS ONE MODEL'S. The experts' count, the layers that have them and the bytes of one expert (every
``blk.N.*_exps.*`` tensor, divided by the expert count) come from the GGUF's header; the routing from the logs,
whose header carries its own geometry. Several logs (one a text) are ranked together, each by its misses a token,
so a longer text does not outweigh a shorter one.

THE PLACEMENT FILE (JSON, keys sorted, written the same way every time: the same inputs give the same bytes)::

    format      "moe-split-placement/1"
    hash        "sha256:<hex>" of canonical_text(), below
    mode        "activations" (the member evaluates its experts) or "weights" (it serves their bytes)
    model       architecture, name, fingerprint (below), n_expert, n_expert_used, n_embd (the experts' own
                width, what crosses to the member; the embedding length on most models), expert_layers,
                expert_bytes (one expert's bytes in each layer)
    budget      bytes (the member's budget), bytes_used, experts
    members     one entry a member: member (its index), experts, bytes, layers {"<block>": [expert ids, ascending]}
    files       only when the member runs from a MEMBER FILE (llmvp.py --member-file) and not from a whole GGUF: one entry a member,
                experts, bytes, layers: every expert in its file, its own set and the next-ranked by the follow table up to
                ``--file-mib`` (of experts; the file's header adds some MB). A set that follows the text moves among these only
    follow      misses {"<block>": [one number an expert]}: its card misses a token, averaged over the ranked texts. What a
                member whose set follows the text starts from (FOLLOW.md); the member does not read it; NOT hashed
    provenance  how it was made (tool, policy, allocation, slots, the logs with their sha256, the tokens ranked
                on, the in-sample share of card misses); NOT hashed, so a log moved on disk changes nothing

THE HASH is what the split's handshake compares (PLAN.md section 6, HELLO's "placement hash"). It is the sha256 of
this text, one line each, ``\\n`` after every line, ASCII::

    moe-split-placement/1
    fingerprint sha256:<the model's fingerprint>
    mode activations
    budget_bytes <integer>
    member 0
    layer <block> <expert id> <expert id> ...        every expert layer, ascending; ids ascending
    member 1 ...
    file 0                                           only with ``files``: as a member's lines, for each member's file
    layer <block> <expert id> <expert id> ...

so a C++ member can recompute it without a JSON library.

THE MODEL FINGERPRINT (HELLO's "model fingerprint") names the weights, not the files: a copy split into other
parts, or with other metadata, has the same one. It is the sha256 of::

    gguf-model-fingerprint/1
    arch <general.architecture>
    tensor <name> <ggml type id> <ne0>,<ne1>,... <bytes> <sha256 hex of the tensor's first min(bytes, 65536) bytes>

one tensor line a tensor of every part, sorted by name; ``\\n`` after every line. It reads the header and 64 KiB
a tensor (about 44 MB for a 700-tensor model; a trunk's experts are decoded from their pack, and the value is the whole GGUF's), never the whole of the weights: the member's copy is verified once,
in full, when it is made (PLAN.md M1); the fingerprint says, at every boot, that both machines hold that model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
import sys
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np

FORMAT = "moe-split-placement/1"
FINGERPRINT_METHOD = "gguf-model-fingerprint/1"
FINGERPRINT_SAMPLE = 65536
MODES = ("activations", "weights")
#: the loader halves its use counters every this many tokens (llama-moe-stream.cpp MOE_STREAM_HOT_DECAY_TOKENS)
DECAY_TOKENS = 64
READER_MAGIC = 0x32545452  # routing_reader.cpp's file
LOG_MAGIC = 0x524F5554  # dev/moe_stream/patch_log_routing.py's record header

# ggml type id -> (elements a block, bytes a block); gguf-py's GGML_QUANT_SIZES at the streaming tree 66c7a780f
GGML_BLOCKS = {
    0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34), 9: (32, 36),
    10: (256, 84), 11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210), 15: (256, 292),
    16: (256, 66), 17: (256, 74), 18: (256, 98), 19: (256, 50), 20: (32, 18), 21: (256, 110), 22: (256, 82),
    23: (256, 136), 24: (1, 1), 25: (1, 2), 26: (1, 4), 27: (1, 8), 28: (1, 8), 29: (256, 56), 30: (1, 2),
    34: (256, 54), 35: (256, 66), 39: (32, 17), 40: (64, 36), 41: (128, 18), 42: (64, 18), 43: (1, 1),
}  # fmt: skip
GATING = {
    1: "softmax",
    2: "sigmoid",
}  # llama.cpp's expert_gating_func values this tool can replay a lean for
_SHARD = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$")
_EXPERT_TENSOR = re.compile(r"^blk\.(\d+)\.\w*_exps\.\w+$")


# ---------------------------------------------------------------------------------------------- the GGUF's header


@dataclass(frozen=True)
class Tensor:
    name: str
    ggml_type: int
    dims: tuple  # ggml's order, ne0 first
    part: Path
    offset: int  # from the start of its part; means nothing with ``elided``
    n_bytes: int
    #: what inference.gguf_sizes.elided says of a tensor that a trunk names and only its pack holds
    elided: object = None


@dataclass
class Model:
    """A GGUF set's keys (the first part's) and the tensors of every part."""

    parts: list
    kv: dict
    tensors: dict = field(default_factory=dict)

    @property
    def arch(self) -> str:
        return str(self.kv["general.architecture"])

    def key(self, name: str, default=None):
        return self.kv.get(f"{self.arch}.{name}", default)

    @property
    def n_expert(self) -> int:
        return int(self.key("expert_count"))

    @property
    def n_expert_used(self) -> int:
        return int(self.key("expert_used_count"))

    @property
    def n_embd(self) -> int:
        return int(self.key("embedding_length"))

    @property
    def expert_width(self) -> int:
        """What an expert takes and gives, one number for the whole model: what crosses to a member and what the loader's
        log records. The embedding length on most models; Kimi K3.1 projects down to half of it before its experts.
        """
        widths = set()
        for ts in self.expert_tensors().values():
            for t in ts:
                if not t.name.endswith(".weight"):
                    continue  # gpt-oss's biases, [width or hidden, experts]
                # ggml's order: gate and up take [width, hidden], down gives [hidden, width]
                widths.add(t.dims[1 if "ffn_down" in t.name else 0])
        if len(widths) != 1:
            raise ValueError(
                f"the experts take or give {sorted(widths)}: a split carries one width"
            )
        return widths.pop()

    def expert_tensors(self) -> dict:
        """{block: [the tensors that carry the expert dimension]}: every ``blk.N.*_exps.*`` tensor."""
        out: dict = {}
        for t in self.tensors.values():
            m = _EXPERT_TENSOR.match(t.name)
            if m:
                out.setdefault(int(m.group(1)), []).append(t)
        return {b: sorted(ts, key=lambda t: t.name) for b, ts in sorted(out.items())}

    def expert_bytes(self) -> dict:
        """{block: the bytes of one expert}: its share of every expert tensor of the layer."""
        out = {}
        for block, ts in self.expert_tensors().items():
            total = 0
            for t in ts:
                if t.dims[-1] != self.n_expert or t.n_bytes % self.n_expert:
                    raise ValueError(
                        f"{t.name}: last dimension {t.dims[-1]} is not the {self.n_expert} experts"
                    )
                total += t.n_bytes // self.n_expert
            out[block] = total
        return out


def parts_of(path: Path) -> list:
    """Every part of the model ``path`` names: a directory's ``*.gguf`` (projectors excluded), or a part's set."""
    path = Path(path)
    if path.is_dir():
        parts = sorted(
            p for p in path.glob("*.gguf") if not p.name.startswith("mmproj")
        )
    else:
        m = _SHARD.search(path.name)
        if m is None:
            return [path]
        stem = path.name[: m.start()]
        parts = [
            path.parent / f"{stem}-{i:05d}-of-{m.group(2)}.gguf"
            for i in range(1, int(m.group(2)) + 1)
        ]
    missing = [p for p in parts if not p.exists()]
    if not parts or missing:
        raise FileNotFoundError(
            f"{path}: model parts missing: {missing or 'no .gguf files'}"
        )
    return parts


def _read_value(f, t: int):
    fixed = {
        0: "<B",
        1: "<b",
        2: "<H",
        3: "<h",
        4: "<I",
        5: "<i",
        6: "<f",
        7: "<?",
        10: "<Q",
        11: "<q",
        12: "<d",
    }
    if t in fixed:
        fmt = fixed[t]
        return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
    if t == 8:
        (n,) = struct.unpack("<Q", f.read(8))
        return f.read(n).decode("utf-8", "replace")
    if t == 9:
        et, n = struct.unpack("<IQ", f.read(12))
        return [_read_value(f, et) for _ in range(n)]
    raise ValueError(f"unknown GGUF value type {t}")


def _llmvp() -> None:
    """LLMVP's modules, which only a trunk needs: this tool reads whole GGUFs on a machine without them."""
    here = str(Path(__file__).resolve().parents[3] / "llmvp")
    if here not in sys.path:
        sys.path.insert(0, here)


def _absent(kv: dict) -> list:
    """The tensors a trunk's part names and only the pack holds."""
    if "moe_pack.elided.name" not in kv:
        return []
    _llmvp()
    from inference import gguf_sizes

    return gguf_sizes.elided(kv)


def _read_part(path: Path, model: Model, keep_kv: bool) -> None:
    with path.open("rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError(f"{path}: not a GGUF")
        _version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        kv = {}
        for _ in range(n_kv):
            (n,) = struct.unpack("<Q", f.read(8))
            k = f.read(n).decode("utf-8")
            (t,) = struct.unpack("<I", f.read(4))
            kv[k] = _read_value(f, t)
        infos = []
        for _ in range(n_tensors):
            (n,) = struct.unpack("<Q", f.read(8))
            name = f.read(n).decode("utf-8")
            (nd,) = struct.unpack("<I", f.read(4))
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            ttype, off = struct.unpack("<IQ", f.read(12))
            infos.append((name, ttype, dims, off, None))
        infos += [(t.name, t.type, t.dims, 0, t) for t in _absent(kv)]
        align = int(kv.get("general.alignment", 32))
        start = (f.tell() + align - 1) // align * align
    if keep_kv:
        model.kv = kv
    for name, ttype, dims, off, absent in infos:
        if ttype not in GGML_BLOCKS:
            raise ValueError(
                f"{path}: tensor {name} has ggml type {ttype}, not in this tool's table"
            )
        per, nb = GGML_BLOCKS[ttype]
        n = 1
        for d in dims:
            n *= d
        if n % per:
            raise ValueError(
                f"{path}: tensor {name}: {n} elements is not whole blocks of {per}"
            )
        if name in model.tensors:
            raise ValueError(f"tensor {name} is in two parts")
        model.tensors[name] = Tensor(
            name, ttype, tuple(int(d) for d in dims), path, start + off, n // per * nb, absent
        )  # fmt: skip


def read_model(path: Path) -> Model:
    parts = parts_of(path)
    model = Model(parts=parts, kv={})
    for i, p in enumerate(parts):
        _read_part(p, model, keep_kv=i == 0)
    return model


def fingerprint(model: Model, pack: Path | None = None) -> str:
    """The model's fingerprint (the module docstring says how it is made). ``pack``: a trunk's."""
    absent = [t.elided for t in model.tensors.values() if t.elided]
    if absent and pack is None:
        raise ValueError(
            f"{model.parts[0]} is a trunk: --pack names the pack that holds its experts"
        )
    if absent:
        _llmvp()
        from onboarding import expert_pack

        decoded = expert_pack.first_bytes(Path(pack), absent, FINGERPRINT_SAMPLE)
    lines = [FINGERPRINT_METHOD, f"arch {model.arch}"]
    for name in sorted(model.tensors):
        t = model.tensors[name]
        if t.elided:
            head = decoded[name]
        else:
            with t.part.open("rb") as f:
                f.seek(t.offset)
                head = f.read(min(t.n_bytes, FINGERPRINT_SAMPLE))
        dims = ",".join(str(d) for d in t.dims)
        lines.append(
            f"tensor {name} {t.ggml_type} {dims} {t.n_bytes} {hashlib.sha256(head).hexdigest()}"
        )
    return (
        "sha256:"
        + hashlib.sha256(("\n".join(lines) + "\n").encode("ascii")).hexdigest()
    )


def read_matrix(model: Model, name: str) -> np.ndarray:
    """An F32 / F16 tensor as float32, numpy's order (last ggml dimension first)."""
    t = model.tensors[name]
    dtype = {0: np.float32, 1: np.float16}.get(t.ggml_type)
    if dtype is None:
        raise ValueError(f"{name}: ggml type {t.ggml_type}, only F32 / F16 are read")
    n = t.n_bytes // np.dtype(dtype).itemsize
    a = np.fromfile(t.part, dtype=dtype, count=n, offset=t.offset)
    return a.reshape(tuple(reversed(t.dims))).astype(np.float32)


@dataclass
class Router:
    """Each expert layer's router (the matrix, and the selection bias if the model has one) and its gating."""

    gate: dict  # block -> [n_expert, n_embd]
    bias: dict  # block -> [n_expert] (absent when the model has none)
    gating: str

    def probs(self, logits: np.ndarray) -> np.ndarray:
        if self.gating == "sigmoid":
            return 1.0 / (1.0 + np.exp(-logits))
        z = np.exp(logits - logits.max(-1, keepdims=True))
        return z / z.sum(-1, keepdims=True)


def read_router(model: Model, blocks) -> Router:
    func = int(model.key("expert_gating_func", 1))
    if func not in GATING:
        raise ValueError(f"expert_gating_func {func}: this tool replays only {GATING}")
    if int(model.key("expert_group_count", 1) or 1) > 1:
        raise ValueError(
            "expert groups: the group selection is not replayed by this tool"
        )
    gate, bias = {}, {}
    for b in blocks:
        gate[b] = read_matrix(model, f"blk.{b}.ffn_gate_inp.weight")
        if f"blk.{b}.exp_probs_b.bias" in model.tensors:
            bias[b] = read_matrix(model, f"blk.{b}.exp_probs_b.bias")
    return Router(gate=gate, bias=bias, gating=GATING[func])


# --------------------------------------------------------------------------------------------------- routing logs


@dataclass
class RoutingLog:
    """A routing log of one-token calls (patch_log_routing.py's records): for each record, in the order the run
    made them, the layer (block), the token it belongs to, the chosen experts and where each one was (0 a card slot,
    1 the RAM cache, 2 a drive). The router's inputs stay on disk (``x``)."""

    path: Path
    n_used: int
    n_expert: int
    n_embd: int
    layer: np.ndarray
    token: np.ndarray
    ids: np.ndarray
    where: np.ndarray

    @property
    def record_bytes(self) -> int:
        return record_bytes(self.n_used, self.n_expert, self.n_embd)

    @property
    def layers(self) -> list:
        return sorted(int(v) for v in np.unique(self.layer))

    @property
    def n_tokens(self) -> int:
        return int(self.token[-1]) + 1 if len(self.token) else 0

    def x(self, rows) -> np.ndarray:
        """The router's input (the layer's expert input) of the records ``rows``: [len(rows), n_embd] float32."""
        dt = np.dtype(
            {
                "names": ["x"],
                "formats": [(np.float32, self.n_embd)],
                "offsets": [24 + 5 * self.n_used + 2 * self.n_expert],
                "itemsize": self.record_bytes,
            }
        )
        m = np.memmap(self.path, dtype=dt, mode="r", shape=(len(self.layer),))
        return np.array(m["x"][np.asarray(rows, dtype=np.int64)], dtype=np.float32)


def record_bytes(n_used: int, n_expert: int, n_embd: int) -> int:
    return 24 + 4 * n_used + n_used + 2 * n_expert + 4 * n_embd


def read_routing(path: Path, whole: bool = False) -> RoutingLog:
    """routing_reader.cpp's file: a text's routing without the router's inputs or where each expert was. Only the
    tokens that count are kept (the prompt, which the rig reads in batches and without the member, is not), unless
    ``whole``."""
    head = np.fromfile(path, dtype=np.int32, count=6)
    n_tok, n_layers, k, n_expert, first = (int(v) for v in head[1:6])
    blocks = np.fromfile(path, dtype=np.int32, count=n_layers, offset=24)
    ids = np.fromfile(path, dtype=np.int16, offset=24 + 4 * n_layers)
    ids = ids.reshape(n_tok, n_layers, k)[0 if whole else first :].astype(np.int32)
    n = len(ids)
    return RoutingLog(
        path,
        k,
        n_expert,
        0,
        np.tile(blocks, n).astype(np.int32),
        np.repeat(np.arange(n, dtype=np.int32), n_layers),
        ids.reshape(-1, k),
        np.zeros((0, k), dtype=np.uint8),
    )


def read_log(path: Path) -> RoutingLog:
    """Reads a routing log, the loader's or routing_reader's; refuses a loader's log that is not every record one token
    of the same geometry."""
    path = Path(path)
    if int(np.fromfile(path, dtype=np.int32, count=1)[0]) == READER_MAGIC:
        return read_routing(path)
    head = np.fromfile(path, dtype=np.int32, count=6)
    if head.size < 6 or int(head[0]) != LOG_MAGIC:
        raise ValueError(f"{path}: not a routing log")
    _, _, n_ids, n_expert, n_embd, n_tok = (int(v) for v in head)
    if n_tok != 1:
        raise ValueError(
            f"{path}: the first record has {n_tok} tokens; only logs of one-token calls are read"
        )
    rec = record_bytes(n_ids, n_expert, n_embd)
    size = path.stat().st_size
    if size % rec:
        raise ValueError(
            f"{path}: {size} bytes is not whole records of {rec}: mixed record sizes or a torn end"
        )
    dt = np.dtype(
        {
            "names": ["head", "ids", "where"],
            "formats": [(np.int32, 6), (np.int32, n_ids), (np.uint8, n_ids)],
            "offsets": [0, 24, 24 + 4 * n_ids],
            "itemsize": rec,
        }
    )
    m = np.memmap(path, dtype=dt, mode="r", shape=(size // rec,))
    heads = np.array(m["head"])
    same = (heads[:, [0, 2, 3, 4, 5]] == [LOG_MAGIC, n_ids, n_expert, n_embd, 1]).all(1)
    if not same.all():
        raise ValueError(
            f"{path}: record {int(np.argmin(same))} differs in magic or geometry"
        )
    layer = heads[:, 1].astype(np.int32)
    new_token = np.r_[
        True, np.diff(layer) <= 0
    ]  # a token starts where the layer does not climb
    token = (np.cumsum(new_token) - 1).astype(np.int32)
    return RoutingLog(
        path,
        n_ids,
        n_expert,
        n_embd,
        layer,
        token,
        np.array(m["ids"]),
        np.array(m["where"]),
    )


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------------------- the loader's caches, replayed


@dataclass
class Replay:
    """Per record of the log: loads (card misses), how many of them the RAM cache served, slot hits, the experts
    the member evaluated; under a lean also the experts that differ from the router's own choice and the router
    weight kept. ``misses``: [layer index, expert] card misses counted in the tally's tokens.
    """

    loads: np.ndarray
    ram_hits: np.ndarray
    slot_hits: np.ndarray
    remote: np.ndarray
    swapped: np.ndarray | None = None
    kept: np.ndarray | None = None
    own: np.ndarray | None = None
    chosen: np.ndarray | None = None
    misses: np.ndarray | None = None
    uses: np.ndarray | None = None
    loaded: np.ndarray | None = (
        None  # [records, used]: which of the record's experts were loaded
    )


def simulate(
    log: RoutingLog,
    slots: int,
    *,
    remote: dict | None = None,
    ram_slots: int = 0,
    lean: float = 0.0,
    favour_remote: bool = True,
    logits: np.ndarray | None = None,
    router: Router | None = None,
    tally: tuple | None = None,
    keep_chosen: bool = False,
    decay_tokens: int = DECAY_TOKENS,
    move=None,
    keep_loaded: bool = False,
) -> Replay:
    """Replays the log through each layer's card slots under the loader's rule and, with ``ram_slots``, the RAM cache
    as one least-recently-used pool of that many experts across all layers (ram_acquire). ``remote`` {block: expert
    ids the member holds}: those are evaluated by the member, never loaded, and take no slot. ``lean`` (in logits)
    re-chooses each record's experts from ``logits`` [records, n_expert] as the loader's routing lean does: the
    bonus on every expert in the layer's slots (and, with ``favour_remote``, the member's) for the choice only.
    Open loop: the logged inputs are those of the exact run. ``tally`` (first token, end token): count card misses
    and uses per expert over those tokens. ``move(record, layer index, state)``, called before each
    record, may change what the member holds (``state.held``: a set of expert ids a layer) and sees the card slots
    (``state.slot_of``) and the loads and member's shares of the records before; ``keep_loaded`` keeps which experts each record loaded.
    """
    layers = log.layers
    li_of = np.full(max(layers) + 1, -1, dtype=np.int64)
    li_of[layers] = np.arange(len(layers))
    n_l, n_e, k = len(layers), log.n_expert, log.n_used
    rem = [np.zeros(n_e, dtype=bool) for _ in range(n_l)]
    for b, ids in (remote or {}).items():
        if b in layers:
            rem[li_of[b]][np.asarray(ids, dtype=np.int64)] = True
    rem_sets = [set(np.flatnonzero(r).tolist()) for r in rem]
    if lean:
        if logits is None or router is None:
            raise ValueError("a lean needs the router's logits and the router")
        slotmask = [np.zeros(n_e, dtype=np.float32) for _ in range(n_l)]
        favour = [
            r.astype(np.float32) if favour_remote else np.zeros(n_e, np.float32)
            for r in rem
        ]
        bias = [router.bias.get(b, np.zeros(n_e, np.float32)) for b in layers]
    n = len(log.layer)
    loads = np.zeros(n, np.uint8)
    ram_hits = np.zeros(n, np.uint8)
    slot_hits = np.zeros(n, np.uint8)
    n_remote = np.zeros(n, np.uint8)
    swapped = np.zeros(n, np.uint8) if lean else None
    kept = np.zeros(n, np.float64) if lean else None
    own_w = np.zeros(n, np.float64) if lean else None
    chosen_all = np.zeros((n, k), np.int32) if keep_chosen else None
    misses = np.zeros((n_l, n_e), np.int64) if tally else None
    uses = np.zeros((n_l, n_e), np.int64) if tally else None
    loaded = np.zeros((n, k), bool) if keep_loaded else None
    slot_expert = [[-1] * slots for _ in range(n_l)]
    slot_last = [[0] * slots for _ in range(n_l)]
    slot_of: list = [{} for _ in range(n_l)]
    hot = [[0] * n_e for _ in range(n_l)]
    use_ctr = [0] * n_l
    ram: OrderedDict = OrderedDict()
    state = SimpleNamespace(
        held=rem_sets, slot_of=slot_of, loads=loads, remote=n_remote
    )
    decay_every = decay_tokens * n_l
    lidx = li_of[log.layer].tolist()
    ids_rows = log.ids.tolist()
    tok = log.token.tolist()
    t0, t1 = tally if tally else (0, -1)
    for r in range(n):
        li = lidx[r]
        row = ids_rows[r]
        if lean:
            lg = logits[r]
            sel = router.probs(lg + lean * (slotmask[li] + favour[li])) + bias[li]
            row = np.argsort(-sel, kind="stable")[:k].tolist()
            p = router.probs(lg.astype(np.float64))
            own = ids_rows[r]
            kept[r] = p[row].sum()
            own_w[r] = p[own].sum()
            swapped[r] = len(set(row) - set(own))
        if keep_chosen:
            chosen_all[r] = row
        uniq = list(dict.fromkeys(row))
        h = hot[li]
        for e in uniq:
            h[e] += 1
        if (
            r + 1
        ) % decay_every == 0:  # the loader's call counter: every 64 tokens' worth of calls
            for hh in hot:
                for e in range(n_e):
                    hh[e] >>= 1
        if move is not None:
            move(r, li, state)
        rs = rem_sets[li]
        local = [e for e in uniq if e not in rs]
        n_remote[r] = len(uniq) - len(local)
        se, sl, so = slot_expert[li], slot_last[li], slot_of[li]
        counting = t0 <= tok[r] < t1
        if counting:
            for e in uniq:
                uses[li, e] += 1
        keep: set = set()
        n_load = n_ram = 0
        for e in local:
            s = so.get(e)
            if s is not None:
                keep.add(s)
                continue
            v = -1
            for s2 in range(slots):
                if s2 in keep:
                    continue
                if se[s2] < 0:
                    v = s2
                    break
                if v < 0 or (h[se[s2]], sl[s2]) < (h[se[v]], sl[v]):
                    v = s2
            if v < 0:
                raise ValueError(
                    f"layer {layers[li]}: {len(local)} experts in one token and {slots} slots"
                )
            old = se[v]
            if old >= 0:
                del so[old]
                if lean:
                    slotmask[li][old] = 0.0
            se[v] = e
            so[e] = v
            keep.add(v)
            if lean:
                slotmask[li][e] = 1.0
            n_load += 1
            if keep_loaded:
                loaded[r, row.index(e)] = True
            if counting:
                misses[li, e] += 1
            if ram_slots:
                key = li * n_e + e
                if key in ram:
                    ram.move_to_end(key)
                    n_ram += 1
                else:
                    ram[key] = None
                    if len(ram) > ram_slots:
                        ram.popitem(last=False)
        for e in row:
            s = so.get(e)
            if s is not None:
                use_ctr[li] += 1
                sl[s] = use_ctr[li]
        loads[r] = n_load
        ram_hits[r] = n_ram
        slot_hits[r] = len(local) - n_load
    return Replay(
        loads,
        ram_hits,
        slot_hits,
        n_remote,
        swapped,
        kept,
        own_w,
        chosen_all,
        misses,
        uses,
        loaded,
    )


# ------------------------------------------------------------------------------------------------------- placement


def token_range(spec: str | None, n_tokens: int) -> tuple:
    if not spec:
        return (0, n_tokens)
    a, _, b = spec.partition(":")
    lo = int(a) if a else 0
    hi = int(b) if b else n_tokens
    if not 0 <= lo < hi <= n_tokens:
        raise ValueError(f"token range {spec!r} is not inside 0:{n_tokens}")
    return (lo, hi)


def rank_counts(logs: list, slots: int, policy: str, ranges: list) -> dict:
    """{block: per-expert score}: each log's card misses (or uses) a token over its range, summed over the logs."""
    out: dict = {}
    for log, rng in zip(logs, ranges):
        rep = simulate(log, slots, tally=rng)
        counts = rep.misses if policy == "misses" else rep.uses
        n_tok = rng[1] - rng[0]
        for i, b in enumerate(log.layers):
            out[b] = out.get(b, 0) + counts[i] / n_tok
    return out


def choose(counts: dict, cost: dict, budget_bytes: int, allocation: str) -> dict:
    """{block: sorted expert ids} within the budget. Each layer's experts in order of score (ties: the lower id);
    ``even``: the same count a layer, the remainder to the layers whose next expert scores most; ``uneven``: the
    pairs of highest score over all layers. Layers whose experts cost differently are filled by score per byte.
    """
    order = {
        b: np.lexsort((np.arange(len(c)), -np.asarray(c))) for b, c in counts.items()
    }
    blocks = sorted(counts)
    take = dict.fromkeys(blocks, 0)
    left = budget_bytes

    def nxt(
        b,
    ):  # the score per byte of the layer's next expert, or None when the layer is full or unaffordable
        if take[b] >= len(order[b]) or cost[b] > left:
            return None
        return counts[b][order[b][take[b]]] / cost[b]

    if allocation not in ("even", "uneven"):
        raise ValueError(f"allocation {allocation!r}: even or uneven")
    if allocation == "even":  # whole rounds of one expert a layer while a round fits
        while True:
            open_ = [b for b in blocks if take[b] < len(order[b])]
            if not open_ or sum(cost[b] for b in open_) > left:
                break
            for b in open_:
                take[b] += 1
                left -= cost[b]
    done: set = set()  # even: the remainder, one more for a layer at most, best first
    while True:
        cands = [
            (v, -b, b) for b in blocks if b not in done and (v := nxt(b)) is not None
        ]
        if not cands:
            break
        _, _, b = max(cands)
        take[b] += 1
        left -= cost[b]
        if allocation == "even":
            done.add(b)
    return {b: sorted(int(e) for e in order[b][: take[b]]) for b in blocks}


def canonical_text(
    fp: str, mode: str, budget_bytes: int, members: list, files: list | None = None
) -> str:
    lines = [
        FORMAT,
        f"fingerprint {fp}",
        f"mode {mode}",
        f"budget_bytes {int(budget_bytes)}",
    ]
    for what, sets in (("member", members), ("file", files or [])):
        for i, layers in enumerate(sets):
            lines.append(f"{what} {i}")
            for b in sorted(layers, key=int):
                ids = [str(int(e)) for e in sorted(layers[b])]
                lines.append(" ".join(["layer", str(int(b)), *ids]))
    return "\n".join(lines) + "\n"


def placement_hash(
    fp: str, mode: str, budget_bytes: int, members: list, files: list | None = None
) -> str:
    text = canonical_text(fp, mode, budget_bytes, members, files)
    return "sha256:" + hashlib.sha256(text.encode("ascii")).hexdigest()


def read_counts(path: Path, used: int = 8) -> dict:
    """{block: uses a token of each expert}; refuses a layer whose counts are not whole tokens of ``used`` different experts."""
    out, tokens = {}, set()
    for line in path.read_text().splitlines():
        block, *n = map(int, line.split("\t"))
        n = np.array(n)
        t, rest = divmod(int(n.sum()), used)
        if rest or n.max() > t or n.min() < 0:
            raise ValueError(
                f"{path}: block {block}: not {used} different experts a token"
            )
        tokens.add(t)
        out[block] = n / t
    if len(tokens) != 1:
        raise ValueError(f"{path}: the layers saw {sorted(tokens)} tokens")
    return out


def build_from_counts(
    model: Model, fp: str, path: Path, budget_bytes: int, allocation: str
) -> dict:
    """The placement from a calibration pass's use counts; they are the follow table's scores too."""
    counts, cost = read_counts(path, model.n_expert_used), model.expert_bytes()
    if set(counts) != set(cost) or any(
        len(c) != model.n_expert for c in counts.values()
    ):
        raise ValueError(f"{path}: its layers and experts are not the model's")
    chosen = choose(counts, cost, budget_bytes, allocation)
    held = sum(counts[b][v].sum() for b, v in chosen.items() if v)
    provenance = {
        "tool": "dev/moe_stream/split/placement.py", "policy": "uses", "allocation": allocation,
        "counts": {"path": str(path), "sha256": file_sha256(path)},
        "in_sample_share": float(held / sum(c.sum() for c in counts.values())),
    }  # fmt: skip
    return document(model, fp, chosen, cost, budget_bytes, provenance, counts)


def build(
    model: Model,
    fp: str,
    logs: list,
    *,
    budget_bytes: int,
    slots: int,
    policy: str = "misses",
    allocation: str = "even",
    ranges: list | None = None,
    mode: str = "activations",
    log_meta: list | None = None,
) -> dict:
    """The placement (a dict, as written) for one member."""
    if mode not in MODES:
        raise ValueError(f"mode {mode!r}: one of {MODES}")
    if policy not in ("misses", "uses"):
        raise ValueError(f"policy {policy!r}: misses or uses")
    cost = model.expert_bytes()
    if not cost:
        raise ValueError("the model has no routed-expert tensors")
    for log in logs:
        if (log.n_expert, log.n_used, log.n_embd or model.expert_width) != (
            model.n_expert,
            model.n_expert_used,
            model.expert_width,
        ):
            raise ValueError(
                f"{log.path}: experts / used / width {log.n_expert} / {log.n_used} / {log.n_embd} are not the "
                f"model's {model.n_expert} / {model.n_expert_used} / {model.expert_width}"
            )
        if set(log.layers) != set(cost):
            raise ValueError(
                f"{log.path}: its layers are not the model's expert layers {sorted(cost)}"
            )
    ranges = ranges or [(0, log.n_tokens) for log in logs]
    counts = rank_counts(logs, slots, policy, ranges)
    chosen = choose(counts, cost, budget_bytes, allocation)
    in_sample = sum(counts[b][v].sum() for b, v in chosen.items() if v) / sum(
        c.sum() for c in counts.values()
    )
    provenance = {
        "tool": "dev/moe_stream/split/placement.py",
        "policy": policy,
        "allocation": allocation,
        "slots": slots,
        "evict_rule": f"the loader's (use counter halved every {DECAY_TOKENS} tokens, ties least recent)",
        "logs": log_meta or [{"path": str(log.path)} for log in logs],
        "rank_tokens": [list(r) for r in ranges],
        "in_sample_share": float(in_sample),
    }
    if policy == "misses":
        follow = counts
    else:
        follow = rank_counts(logs, slots, "misses", ranges)
    follow = {b: c / len(logs) for b, c in follow.items()}
    return document(model, fp, chosen, cost, budget_bytes, provenance, follow, mode)


def document(
    model: Model,
    fp: str,
    chosen: dict,
    cost: dict,
    budget_bytes: int,
    provenance: dict,
    follow: dict,
    mode: str = "activations",
) -> dict:
    """The placement file's content for one member's ``chosen`` {block: expert ids}. ``follow``: {block: each expert's
    card misses a token}."""
    n = sum(len(v) for v in chosen.values())
    used = sum(cost[b] * len(v) for b, v in chosen.items())
    layers = {str(b): v for b, v in chosen.items()}
    return {
        "format": FORMAT,
        "hash": placement_hash(fp, mode, budget_bytes, [layers]),
        "mode": mode,
        "model": {
            "architecture": model.arch,
            "name": str(model.kv.get("general.name", "")),
            "fingerprint": fp,
            "fingerprint_method": FINGERPRINT_METHOD,
            "n_expert": model.n_expert,
            "n_expert_used": model.n_expert_used,
            "n_embd": model.expert_width,
            "expert_layers": sorted(cost),
            "expert_bytes": {str(b): c for b, c in cost.items()},
        },
        "budget": {"bytes": int(budget_bytes), "bytes_used": int(used), "experts": n},
        "members": [{"member": 0, "experts": n, "bytes": int(used), "layers": layers}],
        "follow": {
            "misses": {
                str(b): [round(float(v), 6) for v in c] for b, c in follow.items()
            }
        },
        "provenance": provenance,
    }


def file_layers(doc: dict) -> list | None:
    """Each member file's {"<block>": ids}, or None for members that run from whole GGUFs."""
    return [f["layers"] for f in doc["files"]] if "files" in doc else None


def with_file(doc: dict, file_bytes: int) -> dict:
    """``doc`` for a member that runs from a file of ``file_bytes`` bytes of experts: its set, and then the experts the follow
    table ranks next, over all the layers it holds any of. Those the table never saw missed come last, a round of one a layer at a time.
    """
    cost = {int(b): c for b, c in doc["model"]["expert_bytes"].items()}
    (member,) = doc["members"]
    held = {int(b): ids for b, ids in member["layers"].items()}
    if file_bytes < member["bytes"]:
        raise ValueError(
            f"a file of {file_bytes} bytes does not hold the member's own set of {member['bytes']}"
        )
    counts = {}
    for b, ids in held.items():
        if ids:
            misses = np.array(doc["follow"]["misses"][str(b)], dtype=np.float64)
            order = np.lexsort((np.arange(len(misses)), -misses))
            place = np.empty(len(misses))
            place[order] = np.arange(len(misses))
            # under the table's last digit (1e-6): it orders the layers' tails and nothing else
            counts[b] = misses + 1e-7 * (1 - place / len(misses))
            counts[b][ids] = np.inf
    chosen = choose(counts, cost, file_bytes, "uneven")
    layers = {str(b): chosen.get(b, []) for b in held}
    parts = (doc["mode"], doc["budget"]["bytes"], [member["layers"]], [layers])
    n = sum(map(len, layers.values()))
    used = sum(cost[int(b)] * len(ids) for b, ids in layers.items())
    return {
        **doc,
        "hash": placement_hash(doc["model"]["fingerprint"], *parts),
        "files": [{"member": 0, "experts": n, "bytes": used, "layers": layers}],
        "provenance": {**doc["provenance"], "file_bytes_asked": int(file_bytes)},
    }


def dumps(placement: dict) -> str:
    return json.dumps(placement, indent=1, sort_keys=True) + "\n"


def verify(placement: dict, model: Model | None = None, fp: str | None = None) -> list:
    """What is wrong with a placement (an empty list when nothing is): its hash, its budget, and against a model its
    fingerprint, layers and expert ids."""
    errs = []
    members = [m["layers"] for m in placement["members"]]
    h = placement_hash(
        placement["model"]["fingerprint"],
        placement["mode"],
        placement["budget"]["bytes"],
        members,
        file_layers(placement),
    )
    if h != placement["hash"]:
        errs.append(f"hash {placement['hash']} is not the content's {h}")
    cost = {int(b): c for b, c in placement["model"]["expert_bytes"].items()}
    for m in placement["members"]:
        used = sum(cost[int(b)] * len(v) for b, v in m["layers"].items())
        if used > placement["budget"]["bytes"]:
            errs.append(
                f"member {m['member']}: {used} bytes over the budget of {placement['budget']['bytes']}"
            )
        for b, v in m["layers"].items():
            if len(set(v)) != len(v) or any(
                not 0 <= e < placement["model"]["n_expert"] for e in v
            ):
                errs.append(
                    f"member {m['member']}, layer {b}: ids repeated or out of range"
                )
    for m, layers in zip(placement["members"], file_layers(placement) or []):
        for b, v in m["layers"].items():
            if lacks := sorted(set(v) - set(layers.get(b, []))):
                errs.append(
                    f"member {m['member']}, layer {b}: expert {lacks[0]} is not in its file"
                )
    if model is not None:
        fp = fp or fingerprint(model)
        if fp != placement["model"]["fingerprint"]:
            errs.append(
                f"model fingerprint {fp} is not the placement's {placement['model']['fingerprint']}"
            )
        if {str(b): c for b, c in model.expert_bytes().items()} != placement["model"][
            "expert_bytes"
        ]:
            errs.append("the model's expert layers or bytes are not the placement's")
    return errs


def file_name(name: str, placement: dict) -> str:
    """What a placement file is called: its model's name and fingerprint, so that two models of one shape are not confused."""
    fp = placement["model"]["fingerprint"].removeprefix("sha256:")[:12]
    return f"{name}.{fp}.{placement['budget']['bytes'] >> 30}g.json"


def restamped(doc: dict, model: Model, fp: str, source: str) -> dict:
    """``doc``'s experts for another model of the same shape, whose own routing nobody has ranked: its provenance says so. ``doc``'s
    own hash must hold first."""
    parts = (doc["mode"], doc["budget"]["bytes"], [m["layers"] for m in doc["members"]], file_layers(doc))  # fmt: skip
    if placement_hash(doc["model"]["fingerprint"], *parts) != doc["hash"]:
        raise ValueError(f"its content is not what its hash {doc['hash']} names")
    ranked = {
        "file": source, "hash": doc["hash"], "fingerprint": doc["model"]["fingerprint"],
        "note": "experts and follow table carried over unchanged: ranked on that model's routing, not on this one's",
    }  # fmt: skip
    return {
        **doc, "hash": placement_hash(fp, *parts),
        "model": {**doc["model"], "fingerprint": fp, "name": str(model.kv.get("general.name", ""))},
        "provenance": {**doc["provenance"], "ranked_on": ranked},
    }  # fmt: skip


def write(placement: dict, out: Path) -> int:
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(dumps(placement))
    os.replace(tmp, out)
    m, b = placement["model"], placement["budget"]
    print(f"wrote {out}\n  hash {placement['hash']}\n  model {m['architecture']} {m['fingerprint']}")  # fmt: skip
    rows = [("the member", placement["members"][0])]
    rows += [("its file", f) for f in placement.get("files", [])]
    for what, x in rows:
        per = [len(v) for v in x["layers"].values()]
        print(f"  {what}: {x['experts']} experts, {x['bytes']} bytes; a layer {min(per)}-{max(per)}")  # fmt: skip
    print(f"  budget {b['bytes']} bytes")
    return 0


def main(argv: list | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--model", type=Path, help="the GGUF (any part, or the directory of its parts)"
    )
    ap.add_argument(
        "--log",
        type=Path,
        action="append",
        default=[],
        help="a routing log; repeat for more texts",
    )
    ap.add_argument(
        "--budget-mib", type=float, help="the member's budget for expert weights, MiB"
    )
    ap.add_argument("--budget-bytes", type=int)
    ap.add_argument(
        "--slots",
        type=int,
        help="the config's card slots a layer (the card misses are counted there)",
    )
    ap.add_argument("--policy", choices=("misses", "uses"), default="misses")
    ap.add_argument("--allocation", choices=("even", "uneven"), default="even")
    ap.add_argument(
        "--rank-tokens",
        action="append",
        default=[],
        help="A:B, one a log (default: all its tokens)",
    )
    ap.add_argument(
        "--counts",
        type=Path,
        help="llama-imatrix's <matrix>.experts.tsv, in place of --log",
    )
    ap.add_argument(
        "--pack", type=Path, help="with a trunk as --model: its expert pack"
    )
    ap.add_argument(
        "--file-mib",
        type=float,
        help="the member runs from a file of its own experts (llmvp.py --member-file) of at most this many MiB of them",
    )
    ap.add_argument(
        "--with-file",
        type=Path,
        help="give this placement a member file of --file-mib and write it to --out; its set stays, its hash is another one",
    )
    ap.add_argument("--mode", choices=MODES, default="activations")
    ap.add_argument("--out", type=Path)
    ap.add_argument(
        "--verify",
        type=Path,
        help="check a placement file (and, with --model, against the model)",
    )
    ap.add_argument(
        "--restamp",
        type=Path,
        help="give --model this placement of another model of the same shape: the same experts and follow table under --model's fingerprint, "
        "written into the directory --out as <--name>.<fingerprint's start>.<budget>g.json",
    )
    ap.add_argument(
        "--name", help="--restamp: the model's name, as its directory has it"
    )
    a = ap.parse_args(argv)
    file_bytes = None if a.file_mib is None else int(round(a.file_mib * 1024 * 1024))
    if a.with_file:
        if not a.out or file_bytes is None:
            ap.error("--with-file needs --file-mib and --out")
        doc = json.loads(a.with_file.read_text())
        errs = verify(doc)
        for e in errs:
            print(f"FAIL: {e}")
        return 1 if errs else write(with_file(doc, file_bytes), a.out)
    if a.restamp:
        if not (a.model and a.out and a.name):
            ap.error("--restamp needs --model, --name and --out")
        model = read_model(a.model)
        fp = fingerprint(model, a.pack)
        placement = restamped(
            json.loads(a.restamp.read_text()), model, fp, a.restamp.name
        )
        errs = verify(placement, model, fp)
        for e in errs:
            print(f"FAIL: {e}")
        if not errs:
            out = a.out / file_name(a.name, placement)
            out.write_text(dumps(placement))
            print(
                f"{out}: {placement['hash']}, {placement['budget']['experts']} experts"
            )
        return 1 if errs else 0
    if a.verify:
        placement = json.loads(a.verify.read_text())
        model = read_model(a.model) if a.model else None
        errs = verify(placement, model, fingerprint(model, a.pack) if model else None)
        for e in errs:
            print(f"FAIL: {e}")
        if not errs:
            print(f"ok: {placement['hash']}, {placement['budget']['experts']} experts")
        return 1 if errs else 0
    ranked = a.counts if a.counts else a.log and a.slots
    if (
        not (a.model and ranked and a.out)
        or (a.budget_mib is None) == (a.budget_bytes is None)
        or (a.counts and a.log)
    ):
        ap.error(
            "--model, --out, one of --budget-mib / --budget-bytes, and either --counts or --log with --slots are needed"
        )
    budget = (
        a.budget_bytes
        if a.budget_bytes is not None
        else int(round(a.budget_mib * 1024 * 1024))
    )
    model = read_model(a.model)
    if a.counts:
        placement = build_from_counts(
            model, fingerprint(model, a.pack), a.counts, budget, a.allocation
        )
        print(f"{placement['provenance']['in_sample_share']:.3f} of the counted uses")
        return write(placement if file_bytes is None else with_file(placement, file_bytes), a.out)  # fmt: skip
    logs = [read_log(p) for p in a.log]
    if a.rank_tokens and len(a.rank_tokens) != len(logs):
        ap.error("--rank-tokens: one a log, in the logs' order")
    ranges = [
        token_range(s, lg.n_tokens)
        for s, lg in zip(a.rank_tokens or [None] * len(logs), logs)
    ]
    meta = [
        {"path": str(lg.path), "bytes": lg.path.stat().st_size, "sha256": file_sha256(lg.path), "records": len(lg.layer),
         "tokens": lg.n_tokens}
        for lg in logs
    ]  # fmt: skip
    fp = fingerprint(model, a.pack)
    placement = build(
        model, fp, logs, budget_bytes=budget, slots=a.slots, policy=a.policy, allocation=a.allocation,
        ranges=ranges, mode=a.mode, log_meta=meta,
    )  # fmt: skip
    print(
        f"in-sample share of the ranked {a.policy}: {placement['provenance']['in_sample_share']:.3f}"
    )
    return write(placement if file_bytes is None else with_file(placement, file_bytes), a.out)  # fmt: skip


if __name__ == "__main__":
    sys.exit(main())
