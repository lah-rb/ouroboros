"""The CPU mock's model, placement and requests (rung 2a).

What the wire sees is MiMo's: the placement is rung 1's (P1's placement file,
format "moe-split-placement/1": its hash and the model fingerprint it names are
what the handshake compares; 5,140 experts over layers 1-69; n_embd 6,144, k 8),
and the one-row requests are rung 1c's trace (every (token, layer) of the 1,112-
token routing log: the logged experts the placement gives the member, the
router's weights, the layer's logged input).

What the member computes is not MiMo's: each expert is a SwiGLU FFN with a small
hidden size (n_ff, default 128) drawn from a pool of a few dozen matrices, plus
an output bias of its own, so every (layer, expert) computes something different
and a wrong id is caught. The member and the client build it from the same seed,
and the client checks every RESULT against its own evaluation.

For rung 3 the member holds a gate model's real experts instead (RealExperts, from
mock_experts.py's file), and the client is the streaming tree's own.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

PLACEMENT_FORMAT = "moe-split-placement/1"
TRACE_MAGIC = b"SPLTRC01"
TRACE_HEADER = 128


def _digest(text: str) -> bytes:
    algo, _, hexdigest = text.partition(":")
    if algo != "sha256" or len(hexdigest) != 64:
        raise ValueError(f"expected sha256:<64 hex>, got {text!r}")
    return bytes.fromhex(hexdigest)


@dataclass(frozen=True)
class Placement:
    """One member's entry of a placement file, as the mock needs it."""

    path: str
    hash: bytes
    fingerprint: bytes
    n_embd: int
    n_expert: int
    k: int
    member_index: int
    held: dict[int, np.ndarray]

    @property
    def experts(self) -> int:
        return sum(len(ids) for ids in self.held.values())

    @property
    def layers(self) -> list[int]:
        return sorted(self.held)


def load_placement(path: Path, member_index: int = 0) -> Placement:
    content = json.loads(Path(path).read_text())
    if (
        content.get("format") != PLACEMENT_FORMAT
        or content.get("mode") != "activations"
    ):
        raise ValueError(f"{path}: not an activations {PLACEMENT_FORMAT} placement")
    member = next(m for m in content["members"] if m["member"] == member_index)
    held = {
        int(layer): np.asarray(sorted(ids), dtype=np.int32)
        for layer, ids in member["layers"].items()
    }
    if sum(len(ids) for ids in held.values()) != member["experts"]:
        raise ValueError(
            f"{path}: member {member_index}'s layers do not sum to its count"
        )
    model = content["model"]
    return Placement(
        path=str(path),
        hash=_digest(content["hash"]),
        fingerprint=_digest(model["fingerprint"]),
        n_embd=int(model["n_embd"]),
        n_expert=int(model["n_expert"]),
        k=int(model["n_expert_used"]),
        member_index=member_index,
        held=held,
    )


def perturb(p: Placement) -> Placement:
    """The same placement with one expert of its first layer exchanged for one it
    does not hold, and a hash of its own: what a stale file on the member is."""
    first = p.layers[0]
    ids = p.held[first]
    spare = next(e for e in range(p.n_expert) if e not in set(ids.tolist()))
    held = dict(p.held)
    held[first] = np.sort(np.concatenate([ids[1:], [spare]]).astype(np.int32))
    return replace(p, held=held, hash=hashlib.sha256(p.hash + b"perturbed").digest())


def _weighted_sum(
    model, layer: int, ids: np.ndarray, weights: np.ndarray, x: np.ndarray
) -> np.ndarray:
    """Per row, the sum of weight x expert(x) over its asked pairs (id >= 0),
    experts taken in ascending id; a row with none asked is zero."""
    y = np.zeros((ids.shape[0], model.n_embd), dtype=np.float32)
    for e in np.unique(ids[ids >= 0]):
        rows, cols = np.nonzero(ids == e)
        out = model.expert(layer, int(e), x[rows])
        y[rows] += weights[rows, cols][:, None] * out
    return y


class SyntheticModel:
    """Experts as SwiGLU FFNs over a shared pool, each with its own bias."""

    def __init__(self, *, seed: int, n_embd: int, n_ff: int, pool: int) -> None:
        self.seed = seed
        self.n_embd = n_embd
        self.pool = pool
        self._bias: dict[tuple[int, int], np.ndarray] = {}
        rng = np.random.default_rng([seed, 0])
        s_in = np.float32(1.0 / np.sqrt(n_embd))
        s_ff = np.float32(1.0 / np.sqrt(n_ff))
        self.gate = rng.standard_normal((pool, n_ff, n_embd), dtype=np.float32) * s_in
        self.up = rng.standard_normal((pool, n_ff, n_embd), dtype=np.float32) * s_in
        self.down = rng.standard_normal((pool, n_embd, n_ff), dtype=np.float32) * s_ff

    @property
    def nbytes(self) -> int:
        mats = self.gate.nbytes + self.up.nbytes + self.down.nbytes
        return mats + sum(b.nbytes for b in self._bias.values())

    def bias(self, layer: int, expert: int) -> np.ndarray:
        key = (layer, expert)
        b = self._bias.get(key)
        if b is None:
            rng = np.random.default_rng([self.seed, 1, layer, expert])
            b = rng.standard_normal(self.n_embd, dtype=np.float32) * np.float32(0.05)
            self._bias[key] = b
        return b

    def expert(self, layer: int, expert: int, x_rows: np.ndarray) -> np.ndarray:
        p = (layer * 131 + expert * 7) % self.pool
        g = x_rows @ self.gate[p].T
        u = x_rows @ self.up[p].T
        h = g / (np.float32(1.0) + np.exp(-g)) * u
        return h @ self.down[p].T + self.bias(layer, expert)

    def weighted_sum(
        self, layer: int, ids: np.ndarray, weights: np.ndarray, x: np.ndarray
    ) -> np.ndarray:
        return _weighted_sum(self, layer, ids, weights, x)


class RealExperts:
    """A gate model's own experts, float32 (mock_experts.py's file): the FFN each computes is the model's. ``swap``
    maps (layer, expert) to the expert evaluated in its place: the fault a correctness gate must catch.
    """

    def __init__(self, path: Path, placement: Placement) -> None:
        with np.load(path) as z:
            meta = json.loads(str(z["meta"]))
            arrays = {k: z[k] for k in z.files if k != "meta"}
        if _digest(meta["fingerprint"]) != placement.fingerprint:
            raise ValueError(f"{path}: made from another model than the placement's")
        self.activation = meta["activation"]
        self.n_embd = placement.n_embd
        self.nbytes = sum(a.nbytes for a in arrays.values())
        self.swap: dict[tuple[int, int], int] = {}
        self.layers: dict[int, dict[str, np.ndarray]] = {}
        self.index: dict[tuple[int, int], int] = {}
        for layer, ids in placement.held.items():
            if not len(ids):
                continue
            if not np.array_equal(arrays[f"{layer}.ids"], ids):
                raise ValueError(f"{path}: layer {layer} is not the placement's")
            self.layers[layer] = {
                k: arrays[f"{layer}.{k}"]
                for k in ("gate", "up", "down", "gate_b", "up_b", "down_b")
                if f"{layer}.{k}" in arrays
            }
            for i, e in enumerate(ids):
                self.index[(layer, int(e))] = i

    def _linear(self, layer: int, part: str, i: int, x: np.ndarray) -> np.ndarray:
        a = self.layers[layer]
        y = x @ a[part][i].T
        return y + a[f"{part}_b"][i] if f"{part}_b" in a else y

    def expert(self, layer: int, expert: int, x_rows: np.ndarray) -> np.ndarray:
        i = self.index[(layer, self.swap.get((layer, expert), expert))]
        g = self._linear(layer, "gate", i, x_rows)
        u = self._linear(layer, "up", i, x_rows)
        if self.activation == "swiglu_oai":  # ggml_swiglu_oai, alpha 1.702, limit 7
            g = np.minimum(g, np.float32(7.0))
            gated = g / (np.float32(1.0) + np.exp(np.float32(-1.702) * g))
            h = gated * (np.clip(u, np.float32(-7.0), np.float32(7.0)) + np.float32(1))
        else:
            h = g / (np.float32(1.0) + np.exp(-g)) * u
        return self._linear(layer, "down", i, h)

    def weighted_sum(
        self, layer: int, ids: np.ndarray, weights: np.ndarray, x: np.ndarray
    ) -> np.ndarray:
        return _weighted_sum(self, layer, ids, weights, x)


class TraceFile:
    """Rung 1c's request trace (P1's trace.py): one record a (token, layer), in
    the order the rig would send them. Yields copies, so no page of the file is
    first touched inside a timed exchange."""

    def __init__(self, path: Path, placement: Placement) -> None:
        with open(path, "rb") as f:
            head = f.read(TRACE_HEADER)
        if head[:8] != TRACE_MAGIC:
            raise ValueError(f"{path}: not a split request trace")
        version, n_embd, k, n_tok = np.frombuffer(head, "<u4", 4, 8)
        (records,) = np.frombuffer(head, "<u8", 1, 24)
        if (version, n_tok) != (1, 1):
            raise ValueError(f"{path}: trace version {version}, {n_tok} rows a record")
        if (n_embd, k) != (placement.n_embd, placement.k):
            raise ValueError(f"{path}: n_embd {n_embd}, k {k} against the placement's")
        if head[32:64] != placement.hash or head[64:96] != placement.fingerprint:
            raise ValueError(f"{path}: made for another placement or model")
        self.n_embd = int(n_embd)
        self.k = int(k)
        dtype = np.dtype(
            [
                ("seq", "<u4"),
                ("layer", "<i4"),
                ("token", "<i4"),
                ("n_tok", "<i4"),
                ("ids", "<i4", (self.k,)),
                ("weights", "<f4", (self.k,)),
                ("x", "<f4", (self.n_embd,)),
            ]
        )
        self.records = np.memmap(
            path, dtype=dtype, mode="r", offset=TRACE_HEADER, shape=(int(records),)
        )

    def requests(self, tokens: int, rows: int = 1):
        """(token, layer, request or None, record indices) in trace order, for
        tokens < tokens. With ``rows`` > 1 a request carries one layer of that
        many consecutive tokens (what a micro-batch or a prompt wave asks), in
        place of a token's own; tokens short of a full batch are left out."""
        layers = self.records["layer"]
        wanted = self.records["token"]
        if rows == 1:
            order = ([i] for i in range(len(self.records)))
        else:
            order = self._batches(np.array(wanted), np.array(layers), tokens, rows)
        for index in order:
            token = int(wanted[index[0]])
            if token >= tokens:
                return
            layer = int(layers[index[0]])
            rec = self.records[index]
            ids = np.array(rec["ids"], dtype=np.int32)
            if not (ids >= 0).any():
                yield token, layer, None, index
                continue
            weights = np.array(rec["weights"], dtype=np.float32)
            x = np.array(rec["x"], dtype=np.float32)
            yield token, layer, (ids, weights, x), index

    @staticmethod
    def _batches(token: np.ndarray, layer: np.ndarray, tokens: int, rows: int):
        at = {(int(t), int(b)): i for i, (t, b) in enumerate(zip(token, layer))}
        for first in range(0, min(tokens, int(token.max()) + 1) - rows + 1, rows):
            for b in np.unique(layer):
                index = [at.get((t, int(b))) for t in range(first, first + rows)]
                if None not in index:
                    yield index


class ReferenceFile:
    """What the member's machine makes of the trace with its own llama.cpp (the
    streaming tree's tools/split-member/split-reference.cpp, "SPLTREF1"): the
    expected RESULT of every record it ran."""

    HEADER = 64

    def __init__(self, path: Path, n_embd: int, records: int) -> None:
        with open(path, "rb") as f:
            head = f.read(self.HEADER)
        version, width = np.frombuffer(head, "<u4", 2, 8)
        (n,) = np.frombuffer(head, "<u8", 1, 16)
        if head[:8] != b"SPLTREF1" or version != 1 or (width, n) != (n_embd, records):
            raise ValueError(f"{path}: not a reference for this trace")
        self.y = np.memmap(
            path, "<f4", "r", offset=self.HEADER, shape=(records, n_embd)
        )
        self.flags = np.fromfile(
            path, np.uint8, offset=self.HEADER + 4 * records * n_embd
        )
        if len(self.flags) != records:
            raise ValueError(f"{path}: cut short")


class SyntheticRequests:
    """Rows the trace has none of (a micro-batch of streams, a prompt wave):
    each row asks Binomial(k, remote_mean / k) of the layer's held experts at
    random positions, router-like weights, random activations."""

    def __init__(
        self, *, seed: int, placement: Placement, rows: int, remote_mean: float
    ) -> None:
        self.seed = seed
        self.p = placement
        self.rows = rows
        self.q = remote_mean / placement.k

    def requests(self, tokens: int):
        k = self.p.k
        for token in range(tokens):
            for layer in self.p.layers:
                rng = np.random.default_rng([self.seed, 3, token, layer])
                counts = rng.binomial(k, self.q, size=self.rows)
                if not counts.any():
                    yield token, layer, None, None
                    continue
                ids = np.full((self.rows, k), -1, dtype=np.int32)
                w = np.exp(rng.standard_normal((self.rows, k)).astype(np.float32))
                weights = (w / w.sum(axis=1, keepdims=True)).astype(np.float32)
                held = self.p.held[layer]
                for r, c in enumerate(counts):
                    if c:
                        pos = rng.choice(k, size=int(c), replace=False)
                        ids[r, pos] = rng.choice(held, size=int(c), replace=False)
                x = rng.standard_normal((self.rows, self.p.n_embd), dtype=np.float32)
                yield token, layer, (ids, weights, x), None
