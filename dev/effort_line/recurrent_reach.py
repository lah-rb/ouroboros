#!/usr/bin/env python3
"""How far back a recurrent layer's state reaches, by the decay gates a model file carries (2026-12-31)

    recurrent_reach.py prior MODEL.gguf [--tails 512,2048,8192,16384] [--read-tps 1200] [--json OUT]       reads a few small tensors; loads no model
    recurrent_reach.py build BUNDLE_DIR --out gate_reader                     gate_reader.cpp, against a bundle and its tree
    recurrent_reach.py ids RECORD.npz --out IDS                               a stored session's tokens, for it
    recurrent_reach.py gates FILE [--prior MODEL.gguf] [--tails ...]          what gate_reader read along that session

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
import subprocess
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


# ── a sketch of the history: chunks read again, then a tail ─────────────────


class Sketch(NamedTuple):
    """``k`` chunks of ``m`` tokens from before the last ``n``, then those. ``kind``: how the chunks are chosen ("tail": none). ``decayed``: the state loses over
    each span left out what its gates would have taken (the prior's rates)."""

    kind: str
    decayed: bool
    k: int
    m: int
    n: int

    @property
    def reads(self) -> int:
        return self.k * self.m + self.n


def parse_sketch(key: str) -> Optional[Sketch]:
    """sample:KxM+N, overlap:KxM+N, either as sample-decayed: and so on, and tail-decayed:N; None for any other key."""
    m = re.fullmatch(r"(sample|overlap)(-decayed)?:(\d+)x(\d+)\+(\d+)", key)
    if m:
        s = Sketch(m[1], bool(m[2]), *(int(x) for x in m.groups()[2:]))
        return s if min(s.k, s.m, s.n) > 0 else None
    m = re.fullmatch(r"tail-decayed:(\d+)", key)
    return Sketch("tail", True, 0, 0, int(m[1])) if m and int(m[1]) else None


def spans(s: Sketch, body: int, pick) -> list:
    """[(first, past the last)] of a body of ``body`` tokens that the sketch reads, in order, touching ones as one. ``pick(count, k)``: which ``k`` of the
    ``count`` whole chunks that lie before the tail."""
    if body < s.reads:
        raise ValueError(f"a sketch of {s.reads} tokens of a body of only {body}")
    chunks = sorted(pick((body - s.n) // s.m, s.k)) if s.k else []
    out: list = []
    for lo, hi in [(i * s.m, (i + 1) * s.m) for i in chunks] + [(body - s.n, body)]:
        if out and out[-1][1] == lo:
            out[-1] = (out[-1][0], hi)
        else:
            out.append((lo, hi))
    return out


def by_chance(seed: int):
    """Chunks drawn evenly over the history."""
    return lambda count, k: [int(i) for i in np.random.default_rng(seed).choice(count, k, replace=False)]  # fmt: skip


def by_overlap(body: Sequence[int], m: int, asked: Sequence[int]):
    """The chunks that share most with the question: a token counts by how few chunks hold it. No pass of a model."""

    def pick(count: int, k: int) -> list:
        held = [set(body[i * m : (i + 1) * m]) for i in range(count)]
        worth = {t: math.log(count / n) for t in set(asked) if (n := sum(t in h for h in held))}  # fmt: skip
        score = [sum(worth[t] for t in h & worth.keys()) for h in held]
        return sorted(range(count), key=lambda i: (-score[i], -i))[:k]

    return pick


def covered(rates: np.ndarray, length: int, where: Sequence[tuple]) -> np.ndarray:
    """Of what a full read of ``length`` tokens leaves in each gate's state, the share the tokens in ``where`` wrote, at a constant rate a gate. The gates' decay
    alone: every token writes alike, and nothing is erased."""
    r = np.maximum(np.asarray(rates, float), 1e-12)

    def wrote(
        lo, hi
    ):  # the sum of exp(-r (length - 1 - t)) over lo <= t < hi, but for a factor all share
        return np.exp(-r * (length - hi)) * -np.expm1(-r * (hi - lo))

    return sum(wrote(lo, hi) for lo, hi in where) / wrote(0, length)


# ── the decay a session's tokens really applied ──────────────────────────────

MAGIC = 0x45544147  # gate_reader.cpp's file


class Gates(NamedTuple):
    tokens: int
    bin: int
    blocks: list
    sums: np.ndarray  # [bins][blocks][gates]: -g summed over a bin's tokens
    beta: np.ndarray  # [blocks][heads]: the mean share a token erases along its own key

    @property
    def mean(self) -> np.ndarray:
        return self.sums.sum(0) / self.tokens


def read_gates(path) -> Gates:
    raw = np.fromfile(path, np.int32)
    magic, n, width, blocks, gates, betas = (int(x) for x in raw[:6])
    bins, at = -(-n // width), 6 + blocks
    a, b = bins * blocks * gates, bins * blocks * betas
    if magic != MAGIC or len(raw) != at + a + b:
        raise SystemExit(f"{path}: not gate_reader's file, or cut short")
    x = raw[at:].view(np.float32).astype(np.float64)
    beta = x[a:].reshape(bins, blocks, betas).sum(0) / n
    return Gates(n, width, [int(v) for v in raw[6:at]], x[:a].reshape(bins, blocks, gates), beta)  # fmt: skip


def left_by(g: Gates, tail: int) -> np.ndarray:
    """[blocks][gates]: the share of a state older than the last ``tail`` tokens that their gates left. Whole bins from the end; of a bin the tail begins in,
    its share of that bin's loss."""
    lost, rest = np.zeros(g.sums.shape[1:]), min(tail, g.tokens)
    for i in range(len(g.sums) - 1, -1, -1):
        size = min(g.bin, g.tokens - i * g.bin)
        took = min(rest, size)
        lost += g.sums[i] * took / size
        rest -= took
        if not rest:
            break
    return np.exp(-lost)


def covered_along(g: Gates, head: int, where: Sequence[tuple]) -> np.ndarray:
    """covered(), at the rates a session's own tokens applied, a bin at a time; its body begins at ``head``."""
    after, total, wrote = np.zeros(g.sums.shape[1:]), 0.0, 0.0
    for i in range(len(g.sums) - 1, -1, -1):
        lo, hi = i * g.bin, min((i + 1) * g.bin, g.tokens)
        r = np.maximum(g.sums[i] / (hi - lo), 1e-12)

        def part(a, b, hi=hi, r=r, after=after):
            return np.exp(-after - r * (hi - b)) * -np.expm1(-r * (b - a)) / -np.expm1(-r)  # fmt: skip

        if hi > head:
            total = total + part(max(lo, head), hi)
        for a, b in ((max(a + head, lo), min(b + head, hi)) for a, b in where):
            if a < b:
                wrote = wrote + part(a, b)
        after = after + g.sums[i]
    return wrote / total


def build_reader(tree: Path, lib: Path, out: Path) -> Path:
    """gate_reader.cpp against a bundle's libraries and the headers of the tree it was built from."""
    source = Path(__file__).with_name("gate_reader.cpp")
    inc = [f"-I{tree / 'include'}", f"-I{tree / 'ggml/include'}"]
    libs = [f"-L{lib}", "-lllama", "-lggml", "-lggml-base", f"-Wl,-rpath,{lib}", f"-Wl,-rpath-link,{lib}"]  # fmt: skip
    subprocess.run(["g++", "-std=c++17", "-O2", "-Wno-deprecated-declarations", *inc, str(source), *libs, "-o", str(out)], check=True)  # fmt: skip
    return out


#: A gate is slow when it holds more than a third of itself over this many tokens.
SLOW = 1_000


def say_covered(a, tau: np.ndarray, body: int, share) -> None:
    """A line an arm: what a full read would have left in the state, and how much of it the arm's tokens wrote, in the quick gates and in the slow."""
    slow = np.asarray(tau) > SLOW
    print(f"\n  OF THE STATE A FULL READ OF {body:,} TOKENS LEAVES, what each arm's tokens wrote (the gates alone); slow: a time constant over {SLOW:,}, {100 * slow.mean():.0f} % of the gates")  # fmt: skip
    print(f"  {'arm':28} {'reads':>7} {'read in':>9} {'quick, mean':>12} {'slow, mean':>11}")  # fmt: skip
    for key in a.arms:
        kind, _, n = key.partition(":")
        s = Sketch("tail", False, 0, 0, int(n)) if kind == "tail" else parse_sketch(key)
        if s is None:
            raise SystemExit(f"{key}: tail:N, sample:KxM+N or overlap:KxM+N")
        if s.reads > body:
            continue
        # an arm that chooses by the question is not known here: chance stands for it
        got = np.mean([share(spans(s, body, by_chance(i))) for i in range(8 if s.k else 1)], axis=0)  # fmt: skip
        print(f"  {key:28} {s.reads:>7,} {s.reads / a.read_tps:>7.1f} s {100 * got[~slow].mean():>10.1f} % {100 * got[slow].mean():>9.1f} %")  # fmt: skip


def show_gates(a) -> None:
    g = read_gates(a.file)
    print(f"{a.file.name}: {g.tokens:,} tokens, {g.sums[0].size:,} gates in {len(g.blocks)} blocks")  # fmt: skip
    say("THE SESSION'S OWN GATES: each at its mean rate over the whole text", summary(g.mean, a.tails, a.read_tps))  # fmt: skip
    print(f"\n  THE LAST TOKENS, as they were: what their gates left of what is older\n  {'tail':>9} {'mean':>9} {'gates still holding 1 %':>24}")  # fmt: skip
    for n in a.tails:
        left = left_by(g, n)
        print(f"  {n:>9,} {100 * left.mean():>7.2f} % {100 * (left >= GONE).mean():>22.2f} %")  # fmt: skip
    print(f"  a token erases {100 * np.median(g.beta):.1f} % along its own key at the median head, {100 * g.beta.min():.1f} to {100 * g.beta.max():.1f} over all: not counted above")  # fmt: skip
    if a.arms:
        say_covered(a, 1 / g.mean, g.tokens - a.head, lambda where: covered_along(g, a.head, where))  # fmt: skip
    if a.prior:
        p = prior(str(a.prior))
        if p.blocks[: len(g.blocks)] != g.blocks or p.rates.shape[1] != g.mean.shape[1]:
            raise SystemExit(f"{a.prior}: not the model these gates were read from")
        ratio = g.mean / p.rates[: len(g.blocks)]
        print(f"  the session's rate over the prior's: median {np.median(ratio):.2f}, 10 % below {np.quantile(ratio, 0.1):.2f}, 10 % above {np.quantile(ratio, 0.9):.2f}")  # fmt: skip


def write_ids(a) -> None:
    """A token record's head and body as gate_reader takes them: what a change of level finds on the seat, without the turn that follows."""
    from inference.token_record import read_record

    record = read_record(a.file)
    prompt = record.header["prompt"]
    ids = np.asarray(record.prompt_ids[: prompt["cached"]], np.int32)
    ids.tofile(a.out)
    print(f"{len(ids):,} ids in {a.out}, a head of {prompt['head']}")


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
    for body in a.body if a.arms else ():
        say_covered(a, 1 / p.rates, body, lambda where, n=body: covered(p.rates, n, where))  # fmt: skip
    if a.json:
        out = {"file": a.file.name, "rule": p.rule, "blocks": p.blocks, "read_tps": a.read_tps, **silent, "spread": moved}  # fmt: skip
        a.json.write_text(json.dumps(out, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    ap.add_argument("what", choices=("prior", "gates", "ids", "build"))
    ap.add_argument("file", type=Path)
    ap.add_argument("--tails", type=lambda s: tuple(int(x) for x in s.split(",")), default=TAILS)  # fmt: skip
    ap.add_argument("--read-tps", type=float, default=1200, help="tokens read a second: a tail's price")  # fmt: skip
    ap.add_argument("--json", type=Path)
    ap.add_argument("--prior", type=Path, help="gates: the model file, to set beside them")  # fmt: skip
    ap.add_argument("--arms", type=lambda s: tuple(s.split(",")), default=(), help="what each wrote of a full read's state: tail:N, sample:KxM+N")  # fmt: skip
    ap.add_argument("--body", type=lambda s: tuple(int(x) for x in s.split(",")), default=(25_000, 60_000), help="prior, --arms: histories of so many tokens")  # fmt: skip
    ap.add_argument("--head", type=int, default=0, help="gates, --arms: the head's tokens, before the body")  # fmt: skip
    ap.add_argument("--out", type=Path, help="ids, build: the file to write")
    a = ap.parse_args()
    if a.what in ("ids", "build") and not a.out:
        ap.error("--out")
    if a.what == "build":
        manifest = json.loads((a.file / "manifest.json").read_text())
        build_reader(Path(manifest["tree"]), a.file / "lib", a.out)
        return
    {"prior": show_prior, "gates": show_gates, "ids": write_ids}[a.what](a)


if __name__ == "__main__":
    main()
