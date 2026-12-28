#!/usr/bin/env python3
"""What a streamed config takes on each card, before a weight is read (2026-12-28).

    .venv/bin/python -m onboarding.card_fit CONFIG        the table for the config as it stands

For a config split by layers (Kimi K3.1 Pro's shape). Three sources:
  weights   the GGUF's headers, each layer on the card the loader puts it on (llama-model.cpp: the first layers on the CPU, the rest by the shares)
  slots, prompt pool    the same headers, an expert's bytes
  context, compute      THE CONTEXT'S OWN WORD: the model is opened on the CPU with ouro_llama's no_alloc, which allocates nothing and reads no weight, and the sizes the
            context prints as it reserves itself are read. The cards are hidden from that process, so it may run beside anything
The compute buffer is the CPU backend's, and each card is taken to need one. Held against the cards on 2026-12-28 (Kimi, Q8_0, 66 layers, 2,048 cells and rows): 1,912 MiB here;
1,914 on the card with the output, 1,656 on the other. What is not priced (the CUDA context, the pack's decoder, the sweep's own buffers) is OTHER: about 455 MiB a card there.
``over`` says what cannot fit even with none of it; ``tight`` what fits only without it. A tensor split has no price here.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, NamedTuple, Optional

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:  # run as a script: the reservation's process
    sys.path.insert(0, str(HERE.parent))

MIB = 1 << 20
#: A 3090's 24,576 MiB less the driver's 453, and on card 0 less the desktop's 400 (reference.yaml S1, S6)
CARDS_MIB = (24576 - 453 - 400, 24576 - 453)
OTHER_MIB = 600


class NoPrice(Exception):
    """This config, or this bundle's log, cannot be priced here."""


class Reservation(NamedTuple):
    """MiB: the attention caches, the recurrent state, one device's compute buffer."""

    kv: float
    state: float
    compute: float


def placed(blocks: int, ngl: int, shares: list) -> list:
    """The card of each layer, the output last; None on the CPU. The loader's own rule (load_tensors, get_layer_buft_list)."""
    n = blocks + 1
    ngl = n if ngl < 0 else min(ngl, n)
    total, edges, at = sum(shares), [], 0.0
    for share in shares:
        at += share
        edges.append(at / total)
    first = n - ngl
    return [
        None if il < first else next(i for i, e in enumerate(edges) if e > (il - first) / ngl)  # fmt: skip
        for il in range(n)
    ]


def read_reservation(said: str) -> Reservation:
    """From the lines a context prints as it is made."""

    def every(pattern: str) -> list:
        return [float(x) for x in re.findall(pattern, said)]

    compute = every(r"sched_reserve: +\S+ compute buffer size = +([\d.]+) MiB")
    if not compute:
        raise NoPrice(f"the context did not say its compute buffer: {said[-600:]}")
    return Reservation(
        sum(every(r"llama_kv_cache\w*: size = +([\d.]+) MiB")),
        sum(every(r"llama_memory_recurrent: size = +([\d.]+) MiB")),
        max(compute),
    )


def reserve(config_raw: dict, bundle: Optional[str]) -> Reservation:
    """The reservation of a raw config, in a process of its own that sees no card."""
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OURO_LLAMA_BUNDLE": bundle or os.environ.get("OURO_LLAMA_BUNDLE", "")}  # fmt: skip
    from onboarding._gate import MAC, CUDA_LIBS, PYTHON

    if not MAC:
        env["LD_LIBRARY_PATH"] = str(CUDA_LIBS)
    r = subprocess.run([PYTHON, __file__, "--reserve"], input=json.dumps(config_raw, default=str), env=env, cwd=HERE.parent,
                       capture_output=True, text=True, errors="replace", timeout=600)  # fmt: skip
    if r.returncode:
        raise NoPrice(f"no reservation: exit {r.returncode}: {r.stderr[-600:]}")
    return read_reservation(r.stderr + r.stdout)


def _reserve_here(raw: dict) -> None:
    from core.config import Config, set_config
    from inference.backends.llama_cpp_backend import LlamaCppBackend
    from inference.load_options import bundle_environment

    config = Config(**raw)
    set_config(config)
    backend = LlamaCppBackend(config)
    mo, co = backend._load_options()
    env = bundle_environment(config.model, backend._moe_tiers())
    env.pop("LLAMA_MOE_STREAM_PROMPT_CARDS", None)  # one device here: the CPU
    os.environ.update(env)
    import ouro_llama
    from ouro_llama.core import Context, Model

    ouro_llama.load(ouro_llama.resolve_bundle(config.model.ouro_bundle))
    mo.pop("tensor_split", None)
    mo |= {"n_gpu_layers": 0, "split_mode": "none", "no_alloc": True, "load_mode": "none", "lazy_mode": "off"}  # fmt: skip
    Context(Model(str(config.model.path), mo), co)
    sys.stdout.flush()
    os._exit(0)


def _sizes(path: str) -> tuple:
    """(layers, {layer: MiB of what always lies on its device}, {layer: whether it has attention} or None), the output as the last layer."""
    from gguf.constants import GGML_QUANT_SIZES

    from inference import gguf_sizes
    from onboarding.gguf_geometry import read_dims

    kv: dict = {}
    rows: list = []
    for part in gguf_sizes.split_parts(path):
        keys, tensors = read_dims(part)
        kv = kv or (keys if "general.architecture" in keys else {})
        rows += tensors
    arch = kv["general.architecture"]
    blocks = int(kv[f"{arch}.block_count"])
    out = dict.fromkeys(range(blocks + 1), 0.0)
    for name, kind, dims in rows:
        if gguf_sizes.EXPERT_TENSOR.match(name) or name.startswith("token_embd"):
            continue  # in the slots; on the CPU
        n = 1
        for d in dims:
            n *= d
        per, size = GGML_QUANT_SIZES[kind]
        m = re.match(r"blk\.(\d+)\.", name)
        out[int(m[1]) if m else blocks] += n // per * size / MIB
    heads = kv.get(f"{arch}.attention.head_count_kv")
    return blocks, out, [bool(h) for h in heads] if isinstance(heads, list) else None


class Price(NamedTuple):
    name: str
    parts: list  # a card: {what: MiB}
    layers: list  # a card: how many

    def _said(self, i: int, need: float) -> str:
        what = ", ".join(f"{k} {v:,.0f}" for k, v in self.parts[i].items() if v)
        return f"card {i} wants {need:,.0f} MiB of {CARDS_MIB[i]:,} ({what})"

    def over(self) -> list:
        need = [sum(p.values()) for p in self.parts]
        return [self._said(i, n) for i, n in enumerate(need) if n > CARDS_MIB[i]]

    def tight(self) -> list:
        need = [sum(p.values()) + OTHER_MIB for p in self.parts]
        return [self._said(i, n) + f", {OTHER_MIB} of it for what has no price" for i, n in enumerate(need)
                if CARDS_MIB[i] < n <= CARDS_MIB[i] + OTHER_MIB]  # fmt: skip

    def table(self) -> str:
        lines = [f"{self.name}, MiB a card" + "".join(f"{k:>13}" for k in self.parts[0]) + f"{'left':>9}"]  # fmt: skip
        for i, p in enumerate(self.parts):
            left = CARDS_MIB[i] - sum(p.values())
            lines.append(f"  card {i}, {self.layers[i]} layers".ljust(len(self.name) + 12) + "".join(f"{v:13,.0f}" for v in p.values()) + f"{left:9,.0f}")  # fmt: skip
        return "\n".join(lines)


def price(config: Any, r: Reservation) -> Price:
    from inference import gguf_sizes

    m = config.model
    if m.split_mode != "layer" or not m.tensor_split or len(m.tensor_split) != 2:
        raise NoPrice(f"{m.name}: only a layer split over two cards, its shares stated, has a price here")  # fmt: skip
    blocks, weights, attention = _sizes(str(m.path))
    g = gguf_sizes.expert_geometry(str(m.path))
    where = placed(blocks, m.n_gpu_layers, list(m.tensor_split))
    keys = [il for il in range(blocks) if attention is None or attention[il]]
    states = [il for il in range(blocks) if attention is None or not attention[il]]
    parts = [dict.fromkeys(("weights", "slots", "context", "compute", "prompt pool"), 0.0) for _ in CARDS_MIB]  # fmt: skip
    for il, card in enumerate(where):
        if card is None:
            continue
        p = parts[card]
        p["weights"] += weights[il]
        p["slots"] += (m.moe_stream_slots or 0) * g.layer_bytes.get(il, 0) / MIB
        p["context"] += r.kv / len(keys) if il in keys else 0
        p["context"] += r.state / len(states) if il in states else 0
    pool = (m.moe_stream_prompt_slots or 0) * max(g.layer_bytes.values(), default=0)
    for i, p in enumerate(parts):
        if i in where:
            p["compute"], p["prompt pool"] = r.compute, pool / MIB
    return Price(m.name, parts, [where.count(i) for i in range(len(CARDS_MIB))])


def of(raw: dict) -> Price:
    """The price of a resolved raw config (the sweep's point). NoPrice where there is none."""
    from core.config import Config

    config = Config(**json.loads(json.dumps(raw, default=str)))
    if config.model.split_mode != "layer":
        raise NoPrice(f"{config.model.name}: no layer split, no price")
    return price(config, reserve(raw, config.model.ouro_bundle))


def main() -> None:
    if sys.argv[1:] == ["--reserve"]:
        _reserve_here(json.load(sys.stdin))
        return
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    import logging

    from core import config as C

    path = C.resolve_config_path(sys.argv[1])
    if path is None:
        sys.exit(f"no config {sys.argv[1]!r}")
    raw = C.keep_nothing(C._resolve_raw_config(path, logging.getLogger("fit"))[0])
    p = of(raw)
    print(p.table())
    for line in p.over() or p.tight() or ["it fits"]:
        print(("CANNOT FIT: " if p.over() else "") + line)


if __name__ == "__main__":
    main()
