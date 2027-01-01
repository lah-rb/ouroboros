#!/usr/bin/env python3
"""How far back a recurrent layer's state reaches, by the decay gates a model file carries (2026-12-31)

    recurrent_reach.py prior MODEL.gguf [--tails 512,2048,8192,16384] [--read-tps 1200] [--json OUT]       reads a few small tensors; loads no model
    recurrent_reach.py gates FILE [--prior MODEL.gguf] [--tails ...] [--read-tps ...]                       what gate_reader.cpp read along a real session

THE QUESTION. To put another thinking level under a session, the last N tokens can be read again behind the new head's recurrent state (splice_parts.py,
tail:N). What the recurrent layers then lack is everything older than N. The operator (2026-12-31): "is it possible to estimate the gate decay from the info
provided in the gguf headers? If so, we can probably calculate the expected reach back. We might be able to go shorter, but this might work to price the max."
The header alone gives the geometry; the decay is in two small tensors a recurrent block carries.

THE RECURRENCE, as llama.cpp computes it (tree plain-b13358 @ 4f72ceabe). A head's state S is a square matrix, and for each token (ggml/src/ggml-cpu/ops.cpp:11509-11534)
    S <- exp(g) S,   then   S <- S + beta k (v - S'k)'        with k of length one (build_gdn_l2_norm)
  delta rule (qwen35, qwen3next, qwen4exp; src/models/qwen35.cpp:424-428):
    g = ssm_a * softplus(alpha.x + ssm_dt.bias)               one gate a head; ssm_a = -exp(A_log), folded by conversion/qwen.py:477-478
  Kimi Delta Attention (kimi-k31; src/models/kimi-k31.cpp:443-462):
    g = gate_lower_bound * sigmoid(-ssm_a * (F_b F_a x + ssm_dt.bias))      one gate a key dimension of a head; the lower bound is -5
x is the block's normalised input (RMS norm times attn_norm.weight).

THE PRIOR: the input's own term at zero. A gate then loses a fixed share a token, rate r = -g, and keeps exp(-N r) of what it held N tokens ago. Its time constant is
1/r tokens; under 1 % is left after 4.6 of them.

WHAT IT LEAVES OUT (HYBRID_CHECK.md section 10 has the directions and sizes):
  the input's term   alpha.x moves every gate at every token. Strictly it is at most |alpha * norm weight| sqrt(width), which allows anything. For an input in no
                     particular direction it has a spread of |alpha * norm weight|; the second table averages the rate over that. softplus is convex, so a term that
                     averages nothing only ever shortens the delta rule's reach. An input that favours a direction can do either, and a file cannot say.
  the erasure        each token also takes beta of what the state holds along its own key: shorter again.
  the layers above   a head's input during the tail comes from layers that are themselves still wrong: longer than its own gate says.
  the attention      its rows from before the tail stay the old head's for good: no gate prices them.
So the prior is a price and a shape, not a proof: `gates` and the instrument's state distances (splice_parts.py run --state-distance) measure it.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import NamedTuple, Optional, Sequence

import numpy as np

LLMVP = Path(__file__).resolve().parents[2] / "llmvp"
sys.path.insert(0, str(LLMVP))

#: A state holds nothing of its past below this share.
GONE = 0.01
TAILS = (512, 2_048, 8_192, 16_384)
QUANTILES = (0.5, 0.9, 0.99, 1.0)


class Prior(NamedTuple):
    rule: str  # "softplus" (the delta rule) or "sigmoid" (Kimi's)
    blocks: list  # the recurrent blocks
    n_blocks: int
    rates: (
        np.ndarray
    )  # [blocks][gates]: what is lost a token, as the exponent, at a silent input
    scale: np.ndarray  # [blocks][gates]: -ssm_a
    bias: np.ndarray
    floor: Optional[float]  # the sigmoid's lower bound
    spread: (
        np.ndarray
    )  # [blocks][gates]: the input term's size in a direction like any other
    bound: np.ndarray  # and the most it can be


class Tail(NamedTuple):
    older: float  # the mean share of a state that is older than the tail
    holding: float  # the share of gates that still hold GONE or more of it


def rate(rule: str, scale, bias, floor, z=0.0) -> np.ndarray:
    """What a gate loses a token (-g) at an input term of ``z``."""
    x = bias + z
    if rule == "softplus":
        return scale * np.logaddexp(0.0, x)
    return -floor / (1.0 + np.exp(-np.clip(scale * x, -700, 700)))


class File:
    """The tensors of a model file, every part of a split one, read one at a time."""

    def __init__(self, path: str):
        from inference.gguf_sizes import split_parts
        from onboarding.gguf_geometry import read_table

        self.kv, self.at = {}, {}
        for part in split_parts(path):
            kv, rows = read_table(part)
            self.kv = {**kv, **self.kv}
            self.at |= {name: (part, ttype, dims, off) for name, ttype, dims, off in rows}  # fmt: skip

    def read(self, name: str) -> np.ndarray:
        """``name`` in float32, its rows first."""
        from gguf import GGMLQuantizationType
        from gguf.quants import dequantize, quant_shape_to_byte_shape

        part, ttype, dims, off = self.at[name]
        kind = GGMLQuantizationType(ttype)
        shape = quant_shape_to_byte_shape(tuple(dims[::-1]), kind)
        raw = np.fromfile(part, np.uint8, count=int(np.prod(shape)), offset=off)
        return dequantize(raw.reshape(shape), kind).astype(np.float64)


def prior(path: str) -> Prior:
    f = File(path)
    arch = f.kv.get("general.architecture")
    blocks = sorted(int(m[1]) for m in (re.fullmatch(r"blk\.(\d+)\.ssm_a", n) for n in f.at) if m)  # fmt: skip
    blocks = [b for b in blocks if f"blk.{b}.ssm_dt.bias" in f.at]
    if not blocks:
        raise SystemExit(f"{path} ({arch}): no recurrent layer with a decay gate (ssm_a and ssm_dt.bias)")  # fmt: skip
    floor = f.kv.get(f"{arch}.kda.gate_lower_bound")
    kimi = f"blk.{blocks[0]}.ssm_f_b.weight" in f.at
    if kimi and floor is None:
        raise SystemExit(f"{path} ({arch}): a factored gate without a lower bound (kimi-linear's) is not priced here")  # fmt: skip
    rule = "sigmoid" if kimi else "softplus"
    scale, bias, spread, width = [], [], [], 0
    for b in blocks:

        def t(name, b=b):
            return f.read(f"blk.{b}.{name}")

        a, d, norm = -t("ssm_a").ravel(), t("ssm_dt.bias").ravel(), t("attn_norm.weight").ravel()  # fmt: skip
        width = len(norm)
        if kimi:  # the gate of a key dimension is a row of F_b F_a
            down = t("ssm_f_a.weight") * norm
            up = t("ssm_f_b.weight")
            spread.append(np.sqrt(np.einsum("ij,jk,ik->i", up, down @ down.T, up)))
        else:
            if f"blk.{b}.ssm_alpha.weight" in f.at:
                alpha = t("ssm_alpha.weight")
            else:  # [beta | alpha] in one tensor
                alpha = t("ssm_beta_alpha.weight")[len(a) :]
            spread.append(np.linalg.norm(alpha * norm, axis=1))
        scale.append(np.repeat(a, len(d) // len(a)))
        bias.append(d)
    scale, bias, spread = map(np.array, (scale, bias, spread))
    return Prior(rule, blocks, int(f.kv.get(f"{arch}.block_count", 0)), rate(rule, scale, bias, floor), scale, bias, floor, spread, spread * math.sqrt(width))  # fmt: skip


def spread_rates(p: Prior) -> np.ndarray:
    """The mean rate of each gate if its input term were as large as an input in no particular direction makes it, and averaged nothing (a normal one)."""
    z = np.linspace(-6, 6, 241)
    w = np.exp(-z * z / 2)
    return sum(x * rate(p.rule, p.scale, p.bias, p.floor, s * p.spread) for s, x in zip(z, w / w.sum()))  # fmt: skip


def at_tail(rates: np.ndarray, n: int) -> Tail:
    left = np.exp(-n * np.asarray(rates).ravel())
    return Tail(float(left.mean()), float((left >= GONE).mean()))


def tail_for(rates: np.ndarray, share: float) -> int:
    """The shortest tail after which ``share`` of the gates hold under GONE of what is older."""
    asks = np.sort(-math.log(GONE) / np.asarray(rates, float).ravel())
    return math.ceil(asks[max(0, math.ceil(share * len(asks) - 1e-9) - 1)])


def summary(rates: np.ndarray, tails: Sequence[int], read_tps: float) -> dict:
    tau = np.sort(1 / np.asarray(rates, float).ravel())
    rows = [("", n) for n in tails] + [(f"{100 * q:g} % of the gates under 1 %" if q < 1 else "all under 1 %", tail_for(rates, q)) for q in (0.9, 0.99, 1.0)]  # fmt: skip
    return {
        "gates": len(tau),
        "time_constants": {("max" if q == 1 else f"{100 * q:g}%"): float(np.quantile(tau, q)) for q in QUANTILES},  # fmt: skip
        "tails": [{"tokens": n, "what": what, **at_tail(rates, n)._asdict(), "seconds": n / read_tps} for what, n in rows],  # fmt: skip
    }


def tokens(n: float) -> str:
    """A count of tokens; above ten million, which no session holds, its size."""
    return f"{n:,.0f}" if n < 1e7 else f"1e{math.floor(math.log10(n))}"


def say(title: str, d: dict) -> None:
    t = d["time_constants"]
    print(f"\n{title}\n  time constants, tokens: " + ", ".join(f"{k} {tokens(v)}" for k, v in t.items()))  # fmt: skip
    print(f"  {'tail':>9} {'read in':>9} {'older than it, mean':>20} {'gates still holding 1 %':>24}")  # fmt: skip
    for r in d["tails"]:
        took = f"{r['seconds']:,.1f} s" if r["tokens"] < 1e7 else "never"
        print(f"  {tokens(r['tokens']):>9} {took:>9} {100 * r['older']:>18.2f} % {100 * r['holding']:>22.2f} %   {r['what']}")  # fmt: skip


def layers(p: Prior) -> str:
    """The blocks whose slowest gate reaches furthest back."""
    worst = sorted(((1 / r.min(), b) for b, r in zip(p.blocks, p.rates)), reverse=True)
    return ", ".join(f"block {b} {tokens(tau)}" for tau, b in worst[:5])


def show_prior(a) -> None:
    p = prior(str(a.file))
    print(f"{a.file.name}: {p.rates.size:,} gates in {len(p.blocks)} of {p.n_blocks} blocks, rule {p.rule}")  # fmt: skip
    silent, moved = (summary(r, a.tails, a.read_tps) for r in (p.rates, spread_rates(p)))  # fmt: skip
    say("THE PRIOR: the input's term at zero", silent)
    print(f"  the longest, by block: {layers(p)}")
    print(f"  the input's term, median gate: {np.median(p.spread):.2f} for an input in no particular direction, {np.median(p.bound):.0f} at the very most; the bias {np.median(p.bias):.2f}")  # fmt: skip
    say("THE SAME, the input's term drawn at that size around zero", moved)
    if a.json:
        out = {"file": a.file.name, "rule": p.rule, "blocks": p.blocks, "read_tps": a.read_tps, **silent, "spread": moved}  # fmt: skip
        a.json.write_text(json.dumps(out, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    ap.add_argument("what", choices=("prior",))
    ap.add_argument("file", type=Path)
    ap.add_argument("--tails", type=lambda s: tuple(int(x) for x in s.split(",")), default=TAILS)  # fmt: skip
    ap.add_argument("--read-tps", type=float, default=1200, help="tokens read a second: a tail's price")  # fmt: skip
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    show_prior(a)


if __name__ == "__main__":
    main()
