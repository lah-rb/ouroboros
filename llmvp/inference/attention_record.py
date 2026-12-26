"""What attention a config computes on a card, and the record beside a CUDA bundle of where that attention is right.
(2026-12-25)

CUDA's flash attention loses weight over a long context at some head shapes, silently (configs/reference.yaml, C1).
``llmvp.py --attention-gate`` measures it (onboarding/attention_gate.py), and what it measured belongs to the bundle,
the card and the shape, not to a config: it is written into the bundle's directory (RECORD_NAME), and the server
refuses to boot a config whose shapes have no pass there. The operator's decision, 2026-12-25; no field of a config and
no variable of the environment gets round it.

The gate and the boot read a model's shapes with the same functions, which are here:

  asked_of          the attentions a config computes, how many keys and rows each sees
  Record            a bundle's record: what was measured on it, on which card, and whether that proves a shape
  refuse_unproven   the boot's question, asked before the model is loaded (inference/backends/llama_cpp_backend.py)

One record a bundle. It holds for one build of it (the tree's commit and the time it was built): a bundle rebuilt in the
same directory has none. Within it one entry a card and shape, with one cell for each key and row count: the farthest any
output was from the truth. A later run replaces the cells it measures again and keeps the others, so a short config's run
does not take a long one's pass away, and a run that failed at 512 rows still proves the rows at which nothing was lost.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import os
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from inference import gguf_sizes

#: the record's file, in the bundle's directory
RECORD_NAME = "attention_gate.json"

#: How far an output may be from the truth: V = 1's from 1, random V's from the double-precision sum (relative).
#: Patched, the worst of MiMo's shape was 0.0014 and 0.0007; the fault reads 0.12 to 0.89 (2026-12-25, RTX 3090).
TOLERANCE = 0.02
#: The attention logits' standard deviation: uniform to peaked.
SPREADS = (0, 1, 2, 4)
#: A shape whose queries see no more keys than this needs no record: the largest key count at which no measured shape is
#: off by more than TOLERANCE on the stock kernel at any row count. The measurements (RTX 3090, 2026-12-25):
#:   1,024 keys   256/256, 16 query and 8 key heads (Gemma 4's sliding layers), to 512 rows: the worst is 0.0065
#:   8,192 keys   192/128, 64 query and 4 key heads (MiMo's full layers): 0.9668 for 1 from 128 rows on at a spread of 4,
#:                so 0.033 off. 512/512, 16 query and 1 key heads (Gemma 4's full layers): 0.0136, within
#: Nothing was measured between the two, and one shape at the lower.
FLOOR_KEYS = 1024

#: Architectures whose graph lets a query see only the keys its indexer picks (attention.indexer.top_k) and its
#: sliding window, read in the trees' src/models/{deepseek41,glm-dsa}.cpp, 2026-12-25. Another architecture with an
#: indexer is probed at its whole window until its graph has been read.
PICKS_ITS_KEYS = ("deepseek41", "glm-dsa")


#: Architectures whose position bias the probe builds as their graph does: a table over the distance, a sink's logit
#: taken off it, a zero sink (the trees' src/models/inkling2.cpp and inkling2-loop.cpp, 2026-12-25). Another
#: architecture with such a table gets no verdict until its graph has been read.
BIASED_BY_DISTANCE = ("inkling2", "inkling2_loop")


class CannotRun(RuntimeError):
    """What a config computes cannot be told, or not measured; the message says why."""


@dataclass(frozen=True)
class Shape:
    """One kind of attention in the model, as one card computes it."""

    key_length: int
    value_length: int
    query_heads: int
    key_heads: int
    #: the most keys one query sees
    keys: int
    #: the values are a view of the keys' first dimensions (MLA)
    values_in_keys: bool
    #: the distances its position bias tells apart; 0: it takes none
    bias_reach: int

    def name(self) -> str:
        extra = ", values inside the keys" if self.values_in_keys else ""
        if self.bias_reach:
            extra += f", a position bias over {self.bias_reach:,} distances"
        return (
            f"{self.key_length}/{self.value_length}, {self.query_heads} query and {self.key_heads} key heads a card, "
            f"up to {self.keys:,} keys{extra}"
        )


# ── the shapes, from the header ──────────────────────────────────────────────


def model_header(path: str) -> tuple[dict, dict[str, list[int]]]:
    """The model's keys and its tensors' dimensions by name, of the whole split set (one part alone may hold only one
    of the two)."""
    from onboarding.gguf_geometry import read_dims

    kv: dict = {}
    dims: dict[str, list[int]] = {}
    for part in gguf_sizes.split_parts(path):
        part_kv, tensors = read_dims(part)
        if "general.architecture" in part_kv:
            kv = part_kv
        dims |= {name: shape for name, _type, shape in tensors}
    if not kv:
        raise CannotRun(f"{path}: no part names general.architecture")
    return kv, dims


def model_shapes(
    kv: Mapping[str, Any], dims: Mapping[str, Sequence[int]], window: int, cards: int
) -> dict[Shape, int]:
    """Every different attention in the model and how many layers have it, by the header (a hybrid's recurrent layers
    carry the same head counts and are in the number). ``cards`` is how many cards share a layer's heads (tensor
    split; 1 otherwise)."""
    arch = kv["general.architecture"]

    def key(name: str, default: Any = None) -> Any:
        return kv.get(f"{arch}.{name}", default)

    layers = int(key("block_count"))

    def per_layer(value: Any, what: str) -> list:
        if not isinstance(value, list):
            return [value] * layers
        if len(value) < layers:
            raise CannotRun(
                f"{arch}: {what} has {len(value)} entries for {layers} layers"
            )
        return value

    query = per_layer(key("attention.head_count"), "head_count")
    keyed = key("attention.head_count_kv")
    keyed = query if keyed is None else per_layer(keyed, "head_count_kv")
    embedding = int(key("embedding_length"))
    key_length = key("attention.key_length")
    value_length = key("attention.value_length")
    sliding = int(key("attention.sliding_window") or 0)
    # one flag a layer; a period or no pattern leaves the layer kinds to llama.cpp's code, so every layer then counts
    # as one that sees the whole window
    pattern = key("attention.sliding_window_pattern")
    windowed = (
        [bool(x) for x in per_layer(pattern, "sliding_window_pattern")]
        if isinstance(pattern, list) and sliding
        else [False] * layers
    )
    picked = key("attention.indexer.top_k") if arch in PICKS_ITS_KEYS else None
    in_keys = bool(key("attention.key_length_mla"))
    # the bias table of a layer is [numbers a distance, distances]
    reach = {
        int(name.split(".")[1]): int(shape[1])
        for name, shape in dims.items()
        if name.endswith(".attn_rel_bias.weight")
    }
    if reach and arch not in BIASED_BY_DISTANCE:
        raise CannotRun(
            f"{arch}: its attention takes a position bias, and nobody has read how its graph gives it to the operation "
            "(BIASED_BY_DISTANCE in inference/attention_record.py)"
        )
    out: Counter = Counter()
    for layer in range(layers):
        hq, hk = int(query[layer] or 0), int(keyed[layer] or 0)
        if not hq or not hk:
            continue  # a layer without attention (a recurrent one that says so)
        dk = int(key_length or embedding // hq)
        dv = int(value_length or embedding // hq)
        seen = window
        if windowed[layer]:
            dk = int(key("attention.key_length_swa") or dk)
            dv = int(key("attention.value_length_swa") or dv)
            seen = min(window, sliding)
        elif picked:
            seen = min(window, int(picked) + sliding)
        # tensor split gives each card whole key heads; one that does not divide stays whole
        part = cards if hk % cards == 0 and hq % cards == 0 else 1
        out[
            Shape(dk, dv, hq // part, hk // part, seen, in_keys, reach.get(layer, 0))
        ] += 1
    if not out:
        raise CannotRun(f"{arch}: no layer states attention heads")
    return dict(out)


def cards_sharing_a_layer(model: Any) -> int:
    """How many cards a layer's heads are cut over: tensor split's, by its stated proportions."""
    if model.split_mode != "tensor":
        return 1
    if not model.tensor_split:
        raise CannotRun(
            "model.split_mode is tensor with no model.tensor_split, so the config does not say over how many cards"
        )
    return sum(1 for share in model.tensor_split if float(share) > 0)


@dataclass(frozen=True)
class Asked:
    """The attentions a config computes on a card."""

    architecture: str
    #: a stream's window: the most keys any query sees
    window: int
    #: the most rows one batch has
    micro_batch: int
    #: each different attention, and how many layers have it
    shapes: Mapping[Shape, int]


def asked_of(model: Any, micro_batch: Optional[int] = None) -> Asked:
    """What a config's model section computes, by its GGUF's header; ``micro_batch`` in place of the config's."""
    window = min(model.n_ctx, model.model_max_context or model.n_ctx)
    kv, dims = model_header(str(model.path))
    return Asked(
        architecture=kv["general.architecture"],
        window=window,
        micro_batch=micro_batch or min(model.n_ubatch, model.n_batch, model.n_ctx),
        shapes=model_shapes(kv, dims, window, cards_sharing_a_layer(model)),
    )


def has_cuda(bundle: Path) -> bool:
    """Whether a bundle computes on CUDA. Metal sums in float (reference.yaml C1)."""
    return (bundle / "lib" / "libggml-cuda.so").exists()


# ── the record ───────────────────────────────────────────────────────────────


def _key(card: str, shape: Shape) -> tuple:
    """What a measurement is of: the card and the shape, whatever number of keys a config lets it see."""
    return (card, *(v for k, v in asdict(shape).items() if k != "keys"))


class Record:
    """The attention measured on one build of a bundle. ``why`` says why there is none, where there is none."""

    def __init__(self, bundle: Path, manifest: Mapping[str, Any]):
        self.path = bundle / RECORD_NAME
        self._head = {
            "commit": manifest["commit"],
            "built": manifest["built"],
            "tolerance": TOLERANCE,
            "spreads": list(SPREADS),
        }
        self._entries: dict[tuple, dict] = {}
        self.why = ""
        if not self.path.exists():
            self.why = f"there is no {self.path}"
            return
        try:
            stored = json.loads(self.path.read_text())
            head = {k: stored[k] for k in self._head}
            entries = {
                (e["card"], *e["shape"].values()): {
                    "card": e["card"],
                    "shape": e["shape"],
                    "cells": {(c["keys"], c["rows"]): c for c in e["cells"]},
                }
                for e in stored["measured"]
            }
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise CannotRun(
                f"{self.path} does not read ({type(exc).__name__}: {exc}): move it away and run the gate again"
            ) from exc
        if (head["commit"], head["built"]) != (manifest["commit"], manifest["built"]):
            self.why = (
                f"{self.path} is another build's ({head['commit'][:12]}, built {head['built']}; the bundle is "
                f"{manifest['commit'][:12]}, built {manifest['built']})"
            )
        elif head != self._head:
            self.why = f"{self.path} was measured with another tolerance or other spreads than the gate's now"
        else:
            self._entries = entries

    def add(
        self, card: str, shape: Shape, cells: Mapping[tuple[int, int], float]
    ) -> None:
        """Keep a run's cells, (keys, rows) -> the farthest any output was from the truth, and write the record."""
        at = dt.datetime.now().isoformat(timespec="seconds")
        what = {k: v for k, v in asdict(shape).items() if k != "keys"}
        entry = self._entries.setdefault(
            _key(card, shape), {"card": card, "shape": what, "cells": {}}
        )
        for (keys, rows), off in cells.items():
            entry["cells"][keys, rows] = {
                "keys": keys,
                "rows": rows,
                "off": off if math.isfinite(off) else None,  # JSON has no infinity
                "at": at,
            }
        self.why = ""
        measured = [
            e | {"cells": [e["cells"][k] for k in sorted(e["cells"])]}
            for e in self._entries.values()
        ]
        text = json.dumps(self._head | {"measured": measured}, indent=1) + "\n"
        part = self.path.with_name(f".{self.path.name}.part")
        part.write_text(text)
        os.replace(part, self.path)

    def proves(self, card: str, shape: Shape, micro_batch: int) -> bool:
        """Whether nothing is lost at any key count up to the shape's and any row count up to ``micro_batch``."""
        return self.rows_proven(card, shape) >= micro_batch

    def rows_proven(self, card: str, shape: Shape) -> int:
        """The most rows at which nothing is lost over the shape's keys; 0 for none. A run measures every key and row
        count of its grid up to its last ones, so a cell stands for all below it where all measured ones hold.
        """
        entry = self._entries.get(_key(card, shape))
        cells = entry["cells"] if entry else {}
        off = [
            at for at, c in cells.items() if c["off"] is None or c["off"] > TOLERANCE
        ]
        return max(
            (
                rows
                for keys, rows in cells
                if keys >= shape.keys
                and not any(k <= keys and r <= rows for k, r in off)
            ),
            default=0,
        )

    def lacks(self, card: str, shape: Shape, micro_batch: int) -> str:
        """Why the record does not prove the shape, for a person."""
        if self.why:
            return self.why
        entry = self._entries.get(_key(card, shape))
        if entry is None:
            return f"{self.path} has no run of it on this card"
        longest = max(keys for keys, _rows in entry["cells"])
        if longest < shape.keys:
            return f"{self.path} has it measured to {longest:,} keys only"
        rows = self.rows_proven(card, shape)
        if not rows:
            return f"by {self.path} it loses attention at every row count"
        return f"{self.path} proves it to {rows} rows, and this config reads {micro_batch} at a time"


# ── the boot ─────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Lack:
    """An attention with no pass on a card."""

    card: str
    #: the card's index among those the bundle sees
    index: int
    shape: Shape
    why: str

    def command(self, config: str) -> str:
        """What measures it. The gate runs on the first card it sees."""
        shown = f"CUDA_VISIBLE_DEVICES={self.index} " if self.index else ""
        return f"cd llmvp && {shown}.venv/bin/python llmvp.py --attention-gate --config {config}"


class AttentionNotProven(RuntimeError):
    """A config does not boot: on a CUDA bundle, an attention of its model over a long window has no pass in the bundle's
    record. ``lacks`` names each; it is empty where the shapes or the cards could not be read.
    """

    def __init__(self, config: str, detail: str, lacks: Sequence[Lack] = ()) -> None:
        self.lacks = tuple(lacks)
        super().__init__(f"{config}: boot refused, long-context attention: {detail}")


def refuse_unproven(model: Any, config: str, bundle: Any) -> None:
    """Raise AttentionNotProven unless every attention of ``model`` (a config's model section) that sees more than
    FLOOR_KEYS keys has a pass in the record of ``bundle`` (ouro_llama's Bundle), on every different card it sees, over
    the config's window and micro-batch. Flash attention off and a bundle without CUDA are not asked.
    """
    if model.flash_attn_type == "off" or not has_cuda(bundle.path):
        return
    try:
        asked = asked_of(model)
        long = [shape for shape in asked.shapes if shape.keys > FLOOR_KEYS]
        if not long:
            return
        record = Record(bundle.path, bundle.manifest)
    except CannotRun as exc:
        raise AttentionNotProven(config, str(exc)) from exc
    cards: dict[str, int] = {}
    for card in bundle.gpu_devices():
        cards.setdefault(card["description"], card["index"])
    if not cards:
        raise AttentionNotProven(
            config, f"the CUDA bundle {bundle.path.name} sees no card to hold it to"
        )
    lacks = [
        Lack(card, index, shape, record.lacks(card, shape, asked.micro_batch))
        for card, index in cards.items()
        for shape in long
        if not record.proves(card, shape, asked.micro_batch)
    ]
    if not lacks:
        return
    named = "; ".join(f"{x.shape.name()}, on {x.card}: {x.why}" for x in lacks)
    commands = " ; ".join(dict.fromkeys(x.command(config) for x in lacks))
    raise AttentionNotProven(
        config,
        f"no pass of the attention gate for {named}. With no server running: {commands} (configs/reference.yaml C2; "
        "C3 when it fails)",
        lacks,
    )
