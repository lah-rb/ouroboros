"""What attention a config computes on a card, and the record beside a CUDA bundle of where that attention is right.
(2026-12-25)

CUDA's flash attention loses weight over a long context at some head shapes, silently (configs/reference.yaml, C1).
``llmvp.py --attention-gate`` measures it (onboarding/attention_gate.py), and what it measured belongs to the bundle,
the card and the shape, not to a config: it is written into the bundle's directory (RECORD_NAME), and the server
refuses to boot a config whose shapes have no pass there. The operator's decision, 2026-12-25; no variable of the
environment gets round it, and no field of a config does without a measurement: a config may state the largest error it
accepts (model.attention_error_accepted, his ruling of the same day), and boots where the record shows no more. Only a
server is refused. A tool that measures loads the bundle and says that it is unproven (his ruling again: "Exempt, with
a notice"): a new bundle is compared with the one before it, which has no record.

The gate and the boot read a model's shapes with the same functions, which are here:

  asked_of          the attentions a config computes, how many keys and rows each sees
  Record            a bundle's record: what was measured on it, on which card, and whether that proves a shape
  standing          how a record stands to what a config computes and accepts: the gate's line and the boot's question
  hold_to_record    the boot's question, answered by who asks (Asker), asked before the model is loaded (inference/backends/llama_cpp_backend.py)

One record a bundle. It holds for one build of it (the tree's commit and the time it was built): a bundle rebuilt in the
same directory has none. Within it one entry a card and shape, with one cell for each key and row count: the farthest any
output was from the truth. A later run replaces the cells it measures again and keeps the others, so a short config's run
does not take a long one's pass away, and a run that failed at 512 rows still proves the rows at which nothing was lost.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import math
import os
from collections import Counter
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

from core.config import ATTENTION_TOLERANCE as TOLERANCE
from inference import gguf_sizes

log = logging.getLogger("llm-mvp")

#: the record's file, in the bundle's directory
RECORD_NAME = "attention_gate.json"

#: the config's field that states the error it accepts
STATED_BY = "model.attention_error_accepted"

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
#: sliding window, read in the trees' src/models/{deepseek41,glm-dsa}.cpp, 2026-12-25, and kimi-k31.cpp, 2026-12-28
#: (build_dsa_layer: every attention layer takes the selection as its mask). Another architecture with an
#: indexer is probed at its whole window until its graph has been read.
PICKS_ITS_KEYS = ("deepseek41", "glm-dsa", "kimi-k31")


#: Architectures whose position bias the probe builds as their graph does: a table over the distance, a sink's logit
#: taken off it, a zero sink (the trees' src/models/inkling2.cpp and inkling2-loop.cpp, 2026-12-25). Another
#: architecture with such a table gets no verdict until its graph has been read.
BIASED_BY_DISTANCE = ("inkling2", "inkling2_loop")


class Asker(Enum):
    """Who loads a model: a server answers people and is refused an unproven attention, a gate measures and is told."""

    SERVER = "server"
    GATE = "gate"


#: what the line a gate is told begins with (notices)
NOTICE = "ATTENTION UNPROVEN"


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

    def _worst(
        self, card: str, shape: Shape, micro_batch: int
    ) -> Optional[tuple[float, int]]:
        """The farthest any output was from the truth at every key count up to the shape's and every row count up to
        ``micro_batch``, and the key count that was measured to; None where the record does not reach that far. A run
        measures every key and row count of its grid up to its last ones, so a cell at or past both stands for all of
        them with the cells below it. Of several such cells the one with the least error counts: one farther past the
        window says more against the shape than the config needs."""
        cells = self._cells(card, shape)
        return min(
            (
                (
                    max(
                        off for (k, r), off in cells.items() if k <= keys and r <= rows
                    ),
                    keys,
                )
                for keys, rows in cells
                if keys >= shape.keys and rows >= micro_batch
            ),
            default=None,
        )

    def _cells(self, card: str, shape: Shape) -> dict[tuple[int, int], float]:
        entry = self._entries.get(_key(card, shape))
        return {
            at: math.inf if c["off"] is None else c["off"]
            for at, c in (entry["cells"] if entry else {}).items()
        }

    def worst(self, card: str, shape: Shape, micro_batch: int) -> Optional[float]:
        """How far off the shape is over its keys at up to ``micro_batch`` rows; None where that was not measured."""
        found = self._worst(card, shape, micro_batch)
        return found[0] if found else None

    def lacks(self, card: str, shape: Shape, micro_batch: int, bound: float) -> str:
        """Why the record does not prove the shape within ``bound``, for a person."""
        if self.why:
            return self.why
        cells = self._cells(card, shape)
        if not cells:
            return f"{self.path} has no run of it on this card"
        longest = max(keys for keys, _rows in cells)
        if longest < shape.keys:
            return f"{self.path} has it measured to {longest:,} keys only"
        rows = sorted({r for k, r in cells if k >= shape.keys})
        held = [r for r in rows if self._worst(card, shape, r)[0] <= bound]
        to = (
            f"holds to {held[-1]} rows, and this config reads {micro_batch} at a time"
            if held
            else "holds at no row count"
        )
        found = self._worst(card, shape, micro_batch)
        if found is None:
            return f"{self.path} has it measured to {rows[-1]} rows only, and this config reads {micro_batch} at a time"
        off, keys = found
        far = f"off by up to {off:.4f}" if math.isfinite(off) else "not finite"
        return f"by {self.path} it is {far} over {keys:,} keys at up to {micro_batch} rows; it {to}"


@dataclass(frozen=True)
class Standing:
    """How a bundle's record stands to what a config computes and accepts."""

    lacks: tuple["Lack", ...]
    #: the farthest off any of it was measured; None where nothing long was, infinite where a value was not finite
    worst: Optional[float]

    @property
    def beyond_tolerance(self) -> bool:
        """Whether what was measured needs a statement of the config's at all."""
        return self.worst is not None and self.worst > TOLERANCE


def standing(
    record: Record,
    cards: Mapping[str, int],
    shapes: Iterable[Shape],
    micro_batch: int,
    accepted: Optional[float],
) -> Standing:
    """The attentions of ``shapes`` that see more than FLOOR_KEYS keys, on each of ``cards`` (name -> index), held to the
    error the config accepts, else to TOLERANCE. What was not measured no statement stands for.
    """
    bound = TOLERANCE if accepted is None else accepted
    lacks, worst = [], []
    for card, index in cards.items():
        for shape in shapes:
            if shape.keys <= FLOOR_KEYS:
                continue
            off = record.worst(card, shape, micro_batch)
            if off is not None:
                worst.append(off)
            if off is None or off > bound:
                why = record.lacks(card, shape, micro_batch, bound)
                lacks.append(Lack(card, index, shape, micro_batch, why))
    return Standing(tuple(lacks), max(worst, default=None))


# ── the boot ─────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Lack:
    """An attention with no pass on a card."""

    card: str
    #: the card's index among those the bundle sees
    index: int
    shape: Shape
    #: the most rows the config reads at a time
    micro_batch: int
    why: str

    def __str__(self) -> str:
        return f"{self.shape.name()}, at up to {self.micro_batch} rows, on {self.card}: {self.why}"

    def command(self, config: str) -> str:
        """What measures it. The gate runs on the first card it sees."""
        shown = f"CUDA_VISIBLE_DEVICES={self.index} " if self.index else ""
        return f"cd llmvp && {shown}.venv/bin/python llmvp.py --attention-gate --config {config}"


class AttentionNotProven(RuntimeError):
    """A config does not boot: on a CUDA bundle, an attention of its model over a long window has no pass in the bundle's
    record. ``lacks`` names each; it is empty where the shapes or the cards could not be read. ``unproven`` is what is
    not proven, without what follows from it for a server.
    """

    def __init__(
        self, config: str, unproven: str, lacks: Sequence[Lack] = (), then: str = ""
    ) -> None:
        self.lacks = tuple(lacks)
        self.unproven = unproven
        super().__init__(
            f"{config}: boot refused, long-context attention: {unproven}{then}"
        )


def notices(text: str) -> list[str]:
    """The lines of a log that say a gate runs on an unproven bundle, each once, from NOTICE on."""
    found = (ln[ln.index(NOTICE) :] for ln in text.splitlines() if NOTICE in ln)
    return list(dict.fromkeys(found))


def hold_to_record(model: Any, config: str, bundle: Any, asker: Asker) -> None:
    """refuse_unproven for a server. A gate loads the bundle all the same and is told in one line."""
    try:
        refuse_unproven(model, config, bundle)
    except AttentionNotProven as exc:
        if asker is Asker.SERVER:
            raise
        log.warning(
            "⚠️ %s: %s on bundle %s, measured all the same: %s",
            NOTICE,
            config,
            bundle.path.name,
            exc.unproven,
        )


def refuse_unproven(model: Any, config: str, bundle: Any) -> None:
    """Raise AttentionNotProven unless every attention of ``model`` (a config's model section) that sees more than
    FLOOR_KEYS keys was measured on ``bundle`` (ouro_llama's Bundle), on every different card it sees, over the config's
    window and micro-batch, with no output farther off than TOLERANCE, or than the config states it accepts. Flash
    attention off and a bundle without CUDA are not asked. Nor is a CUDA bundle that sees no card: the record is a
    card's, and with none in sight no CUDA kernel runs (said in one line: a server that was to run on cards runs on
    the CPU). A statement nothing here needs is warned of, not refused.
    """
    if not has_cuda(bundle.path):
        return
    cards: dict[str, int] = {}
    for card in bundle.gpu_devices():
        cards.setdefault(card["description"], card["index"])
    if not cards:
        log.warning(
            "⚠️ %s: the CUDA bundle %s sees no card: nothing runs on CUDA, and its attention is not held to the "
            "record",
            config,
            bundle.path.name,
        )
        return
    accepted = model.attention_error_accepted
    not_needed = f"{config}: {STATED_BY} {accepted} is not needed, remove it"
    if model.flash_attn_type == "off":
        if accepted is not None:
            log.warning("⚠️ %s: flash attention is off", not_needed)
        return
    try:
        asked = asked_of(model)
        if all(shape.keys <= FLOOR_KEYS for shape in asked.shapes):
            if accepted is not None:
                log.warning(
                    "⚠️ %s: no attention sees more than %d keys", not_needed, FLOOR_KEYS
                )
            return
        record = Record(bundle.path, bundle.manifest)
    except CannotRun as exc:
        raise AttentionNotProven(config, str(exc)) from exc
    stands = standing(record, cards, asked.shapes, asked.micro_batch, accepted)
    if stands.lacks:
        named = "; ".join(str(x) for x in stands.lacks)
        commands = " ; ".join(dict.fromkeys(x.command(config) for x in stands.lacks))
        limit = (
            f"The bound is {TOLERANCE}, and the config states no other"
            if accepted is None
            else f"The config accepts {accepted} ({STATED_BY})"
        )
        raise AttentionNotProven(
            config,
            f"no pass of the attention gate for {named}. {limit}",
            stands.lacks,
            f". With no server running: {commands} (configs/reference.yaml C2; C3 when it fails)",
        )
    if accepted is None:
        return
    if stands.beyond_tolerance:
        log.info(
            "📉 %s: attention measured off by up to %.4f here, within the %s it accepts (%s)",
            config,
            stands.worst,
            accepted,
            STATED_BY,
        )
    else:
        log.warning(
            "⚠️ %s: its attention passes at the ordinary %s here (the worst is %.4f)",
            not_needed,
            TOLERANCE,
            stands.worst,
        )
