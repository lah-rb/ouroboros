#!/usr/bin/env python3
"""Does a CUDA bundle's flash attention sum this config's keys without losing any? (2026-12-25)

    cd llmvp && .venv/bin/python llmvp.py --attention-gate --config <name> [--bundle <bundle>] [--ubatch N]
    cd llmvp && .venv/bin/python llmvp.py --attention-gate --config <name> --shapes      reads the headers, runs nothing

llama.cpp's CUDA kernel for flash attention keeps the weighted sum of the values in half precision. With many query
rows one block sums every key, and past some tens of thousands of keys the small terms no longer count: the attention
comes out short (configs/reference.yaml, C1: the fault, the fix our trees carry, the shapes it covers). Whether a
config meets it depends on the model's head shape, the bundle, the window and the micro-batch, so this gate takes
those four from the config and measures the operation itself, without the model:

  shapes  each different attention in the model, from the GGUF header: key and value length, query and key heads (a
          card's part of them under tensor split), and how many keys one query can see (the window; a sliding
          window's size; for an architecture that picks its keys, the ones it picks);
  probe   attention_probe.cpp, compiled against the bundle's own libraries, on the first card: V = 1, whose true
          answer is 1, and random V against a double-precision sum, at key counts up to the window and row counts
          up to the micro-batch, for uniform to peaked attention;
  gate    every output finite and within TOLERANCE of the truth.

An attention with a position bias (Inkling 2) goes to other kernels than one without: the probe gives the operation
the bias and the sink as that model's graph does, so what is measured is the kernel that serves it (since 2026-12-25;
until then it was NOT SERVED). NOT SERVED now means one of two things, and the line says which: the card has no flash
attention kernel for the shape, or the bundle's tree has no flash attention that takes a position bias.

Exit 0 PASSED · 1 FAILED or NOT SERVED · 2 no verdict (not a CUDA bundle, flash attention off, the probe did not run,
or --device cpu, which proves the probe and says nothing about the card). The record goes to --out as JSON.

The card must have room for the operation (1 to 3 GiB): stop LLMVP first. It covers the text model. A drafter reads a
window of 2,048 keys; a vision encoder's attention has no mask and is not measured here (C1 lists its shapes).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import shutil
import subprocess
import sys
from collections import Counter
from dataclasses import asdict, dataclass, replace
from enum import Enum
from pathlib import Path
from typing import Any, Mapping, Sequence

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:  # run as a script
    sys.path.insert(0, str(HERE.parent))
from inference import gguf_sizes  # noqa: E402
from onboarding._gate import worker_env  # noqa: E402
from onboarding.gguf_geometry import read_dims  # noqa: E402

PROBE_SOURCE = HERE / "attention_probe.cpp"
#: Probes and records: beside the expert packer's encoder, outside the repo.
WORK = Path.home() / "tmp" / "attention_gate"

#: How far an output may be from the truth: V = 1's from 1, random V's from the double-precision sum (relative).
#: Patched, the worst of MiMo's shape was 0.0014 and 0.0007; the fault reads 0.12 to 0.89 (2026-12-25, RTX 3090).
TOLERANCE = 0.02
#: The attention logits' standard deviation: uniform to peaked.
SPREADS = (0, 1, 2, 4)
#: The first key count probed; then it doubles up to the window.
FIRST_KEYS = 8192
#: The CUDA kernel's stride: the KV cache is read in whole blocks of this many keys (fattn-common.cuh).
KEY_STRIDE = 256

#: The (key, value) head shapes the kernel sums in float in our patched trees (upstream pull request #35767, and our
#: own 192/128). configs/reference.yaml C1 has the same list for people; tests/test_attention_gate.py holds the two
#: together. It decides no verdict: it says what a FAILED shape needs.
COVERED = ((64, 64), (128, 128), (192, 128), (256, 256))

#: The kernel an attention with a position bias takes in the trees our bundles are built from (to 2026-12-15), for a
#: batch of two rows and more (one row takes fattn-vec.cuh); COVERED is about the other one, fattn-mma-f16.cuh.
KERNEL_WITH_BIAS = (
    "fattn-tile.cuh, which sums in half precision and which our trees do not change"
)

#: Architectures whose position bias the probe builds as their graph does: a table over the distance, a sink's logit
#: taken off it, a zero sink (the trees' src/models/inkling2.cpp and inkling2-loop.cpp, 2026-12-25). Another
#: architecture with such a table gets no verdict until its graph has been read.
BIASED_BY_DISTANCE = ("inkling2", "inkling2_loop")

#: Architectures whose graph lets a query see only the keys its indexer picks (attention.indexer.top_k) and its
#: sliding window, read in the trees' src/models/{deepseek41,glm-dsa}.cpp, 2026-12-25. Another architecture with an
#: indexer is probed at its whole window until its graph has been read.
PICKS_ITS_KEYS = ("deepseek41", "glm-dsa")


class CannotRun(RuntimeError):
    """The gate can give no verdict; the message says why."""


def served_by(shape: "Shape") -> str:
    """Who computes the shape in the trees our bundles are built from, for a reader; no verdict rests on it."""
    if shape.bias_reach:
        return f"NOT covered: a position bias takes {KERNEL_WITH_BIAS}"
    if (shape.key_length, shape.value_length) in COVERED:
        return "covered in our patched trees"
    return "NOT covered (reference.yaml C1)"


class Verdict(str, Enum):
    PASSED = "PASSED"
    #: an output is not finite or is off by more than TOLERANCE
    FAILED = "FAILED"
    #: the card has no kernel for the shape, or the bundle's tree has no operation that takes its position bias
    NOT_SERVED = "NOT SERVED"
    #: measured on the CPU, which says nothing about the card
    NONE = "NO VERDICT"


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


@dataclass(frozen=True)
class Reading:
    """One line of the probe: every output of one key count, row count and spread. ``worst`` is V = 1's largest
    distance from 1; infinite where an output was not finite."""

    spread: float
    keys: int
    rows: int
    lowest: float
    highest: float
    rel_err: float
    ms: float

    @property
    def worst(self) -> float:
        return max(abs(self.lowest - 1.0), abs(self.highest - 1.0))

    def within(self, tolerance: float = TOLERANCE) -> bool:
        return self.worst <= tolerance and self.rel_err <= tolerance


@dataclass(frozen=True)
class Result:
    shape: Shape
    layers: int
    verdict: Verdict
    why: str
    readings: tuple[Reading, ...] = ()


# ── the shapes, from the header ──────────────────────────────────────────────


def model_header(path: str) -> tuple[dict, dict[str, list[int]]]:
    """The model's keys and its tensors' dimensions by name, of the whole split set (one part alone may hold only one
    of the two)."""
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
            "(BIASED_BY_DISTANCE in onboarding/attention_gate.py)"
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


# ── what the config can produce ──────────────────────────────────────────────


def key_counts(most: int) -> list[int]:
    """FIRST_KEYS doubled up to ``most``, and ``most`` itself in whole strides."""
    last = -(-most // KEY_STRIDE) * KEY_STRIDE
    out = []
    n = FIRST_KEYS
    while n < last:
        out.append(n)
        n *= 2
    return out + [last]


def row_counts(micro_batch: int) -> list[int]:
    """1 doubled up to the micro-batch, and the micro-batch itself: a pass holds any number of rows up to it, and how
    many keys go into one sum changes with the rows in steps, not in one direction."""
    out = []
    n = 1
    while n < micro_batch:
        out.append(n)
        n *= 2
    return out + [micro_batch]


def cards_sharing_a_layer(model: Any) -> int:
    """How many cards a layer's heads are cut over: tensor split's, by its stated proportions."""
    if model.split_mode != "tensor":
        return 1
    if not model.tensor_split:
        raise CannotRun(
            "model.split_mode is tensor with no model.tensor_split, so the config does not say over how many cards"
        )
    return sum(1 for share in model.tensor_split if float(share) > 0)


# ── the probe ────────────────────────────────────────────────────────────────


def bundle_manifest(bundle: Path) -> dict:
    """The manifest of a CUDA bundle whose sources a commit names."""
    manifest = json.loads((bundle / "manifest.json").read_text())
    if not (bundle / "lib" / "libggml-cuda.so").exists():
        raise CannotRun(
            f"{bundle.name} has no CUDA backend: the fault is CUDA's (Metal sums in float, reference.yaml C1)"
        )
    if manifest["dirty"]:
        raise CannotRun(
            f"{bundle.name} was built from uncommitted changes on {manifest['commit'][:12]}, so no commit has the "
            "headers of its libraries"
        )
    return manifest


def build_probe(bundle: Path, work: Path = WORK) -> Path:
    """attention_probe.cpp compiled against ``bundle``: its libraries, and the headers of the commit it was built
    from (its tree may have moved on). The bundle is only read."""
    manifest = bundle_manifest(bundle)
    tree, commit = Path(manifest["tree"]), manifest["commit"]
    here = work / f"{bundle.name}-{commit[:12]}"
    if here.exists():
        shutil.rmtree(here)
    here.mkdir(parents=True)
    headers = subprocess.run(
        ["git", "-C", str(tree), "archive", "--format=tar", commit, "ggml/include"],
        capture_output=True,
    )
    if headers.returncode != 0:
        raise CannotRun(
            f"{bundle.name}: {tree} does not give ggml/include at {commit[:12]}: {headers.stderr.decode()[-300:]}"
        )
    subprocess.run(["tar", "-x", "-C", str(here)], input=headers.stdout, check=True)
    probe, lib = here / "attention_probe", bundle / "lib"
    cmd = ["g++", "-O2", "-std=c++17", "-I", str(here / "ggml" / "include"), str(PROBE_SOURCE), "-o", str(probe),
           "-L", str(lib), "-lggml", "-lggml-base", "-lggml-cpu", "-lggml-cuda", f"-Wl,-rpath,{lib}",
           "-Wl,--disable-new-dtags", "-Wl,--allow-shlib-undefined"]  # fmt: skip
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise CannotRun(
            f"the probe does not compile against {bundle.name}: {r.stderr[-1500:]}"
        )
    return probe


def probe_cmd(probe: Path, device: str, shape: Shape, micro_batch: int) -> list[str]:
    """The probe's command line for one shape, every key count, row count and spread."""

    def joined(values: Sequence[int]) -> str:
        return ",".join(str(v) for v in values)

    return [str(probe), device, str(shape.key_length), str(shape.value_length), str(shape.query_heads),
            str(shape.key_heads), str(int(shape.values_in_keys)), str(shape.bias_reach),
            joined(key_counts(shape.keys)), joined(row_counts(micro_batch)), joined(SPREADS)]  # fmt: skip


#: The probe's exit code for a shape it cannot measure; its last line says why (attention_probe.cpp).
UNSUPPORTED = 4


def read_probe(stdout: str) -> tuple[str, list[Reading]]:
    """The probe's output: the device's name and its readings."""
    device, readings = "", []
    for line in stdout.splitlines():
        row = json.loads(line)
        if "device" in row:
            device = row["device"]
        elif "spread" in row:
            finite = row["finite"]
            numbers = [
                row[k] if finite else math.inf
                for k in ("lowest", "highest", "rel_err", "ms")
            ]
            readings.append(Reading(row["spread"], row["keys"], row["rows"], *numbers))
    return device, readings


def judge(
    shape: Shape, layers: int, micro_batch: int, readings: Sequence[Reading]
) -> Result:
    """The verdict on one shape's readings, which must be all that were asked for."""
    asked = {
        (s, k, r)
        for s in SPREADS
        for k in key_counts(shape.keys)
        for r in row_counts(micro_batch)
    }
    got = [(x.spread, x.keys, x.rows) for x in readings]
    if len(got) != len(asked) or set(got) != asked:
        raise CannotRun(
            f"{shape.name()}: the probe gave {len(got)} of {len(asked)} readings"
        )
    off = [x for x in readings if not x.within()]
    if not off:
        worst = max(readings, key=lambda x: max(x.worst, x.rel_err))
        why = (
            f"all {len(readings)} readings within {TOLERANCE}; the worst is {max(worst.worst, worst.rel_err):.4f}, "
            f"at {worst.keys:,} keys and {worst.rows} rows"
        )
        return Result(shape, layers, Verdict.PASSED, why, tuple(readings))
    first = min(off, key=lambda x: (x.keys, x.rows))
    why = (
        f"{len(off)} of {len(readings)} readings off by more than {TOLERANCE}, "
        f"from {first.keys:,} keys and {first.rows} rows on"
    )
    return Result(shape, layers, Verdict.FAILED, why, tuple(readings))


def remedy(shape: Shape) -> str:
    """What a shape that failed on the card needs (reference.yaml C3)."""
    if shape.bias_reach:
        return (
            f"a position bias takes {KERNEL_WITH_BIAS}: extend that one, or cap the rows until it is "
            "(reference.yaml C3)"
        )
    if (shape.key_length, shape.value_length) in COVERED:
        return "the kernel covers this shape in our patched trees: is this bundle built from one? (reference.yaml C1)"
    return "the kernel does not cover this shape: extend it, or cap the rows until it is (reference.yaml C3)"


def measure(
    probe: Path, device: str, shape: Shape, layers: int, micro_batch: int
) -> tuple[str, Result]:
    """Run the probe for one shape: the device it named, and the result."""
    r = subprocess.run(
        probe_cmd(probe, device, shape, micro_batch),
        capture_output=True,
        text=True,
        env=worker_env(),
    )
    if r.returncode == UNSUPPORTED:
        why = json.loads(r.stdout.splitlines()[-1])["unsupported"]
        return "", Result(shape, layers, Verdict.NOT_SERVED, why)
    if r.returncode != 0:
        raise CannotRun(
            f"{shape.name()}: the probe ended with {r.returncode}: {r.stderr.strip()[-600:]}"
        )
    name, readings = read_probe(r.stdout)
    result = judge(shape, layers, micro_batch, readings)
    if result.verdict is Verdict.FAILED and device == "cuda":
        result = replace(result, why=f"{result.why}; {remedy(shape)}")
    return name, result


# ── the report ───────────────────────────────────────────────────────────────


def table(readings: Sequence[Reading]) -> list[str]:
    """Keys against rows: V = 1's output farthest from 1 over all spreads, starred where a reading is off."""
    keys = sorted({x.keys for x in readings})
    rows = sorted({x.rows for x in readings})
    lines = ["      keys " + "".join(f"{r:>9}" for r in rows) + "   rows"]
    for k in keys:
        cells = []
        for r in rows:
            here = [x for x in readings if x.keys == k and x.rows == r]
            far = max(here, key=lambda x: x.worst)
            value = (
                far.lowest
                if abs(far.lowest - 1) >= abs(far.highest - 1)
                else far.highest
            )
            star = "" if all(x.within() for x in here) else "*"
            cells.append(f"{format(value, '.4f') + star:>9}")
        lines.append(f"{k:>10,} " + "".join(cells))
    return lines


def report(results: Sequence[Result]) -> str:
    lines = []
    for r in results:
        lines += [
            f"{r.verdict.value}  {r.shape.name()} ({r.layers} layers)",
            f"    {r.why}",
        ]
        if r.readings:
            lines += ["    " + line for line in table(r.readings)]
    return "\n".join(lines)


def overall(results: Sequence[Result], device: str) -> Verdict:
    """The config's verdict: every shape passed on the card. A CPU run gives none."""
    if device == "cpu":
        return Verdict.NONE
    for verdict in (Verdict.FAILED, Verdict.NOT_SERVED):
        if any(r.verdict is verdict for r in results):
            return verdict
    return Verdict.PASSED


EXIT = {
    Verdict.PASSED: 0,
    Verdict.FAILED: 1,
    Verdict.NOT_SERVED: 1,
    Verdict.NONE: 2,
}


def run(a: argparse.Namespace) -> int:
    from core.config import export_config, load_named_config
    from ouro_llama._lib import OuroError, resolve_bundle

    try:
        if "provider" in export_config(a.config):
            raise CannotRun(
                f"{a.config} is a remote model: no kernel of ours serves it"
            )
    except KeyError as exc:
        raise CannotRun(str(exc.args[0])) from exc
    m = load_named_config(a.config).model
    if m.flash_attn_type == "off":
        raise CannotRun(f"{a.config} turns flash attention off (model.flash_attn_type)")
    window = min(m.n_ctx, m.model_max_context or m.n_ctx)
    micro_batch = a.ubatch or min(m.n_ubatch, m.n_batch, m.n_ctx)
    try:
        kv, dims = model_header(str(m.path))
    except OSError as exc:
        raise CannotRun(f"{a.config}: the model's header: {exc}") from exc
    shapes = model_shapes(kv, dims, window, cards_sharing_a_layer(m))
    print(
        f"{a.config}: {kv['general.architecture']}, a stream's window {window:,}, micro-batch {micro_batch}"
    )
    if a.shapes:
        for shape, layers in shapes.items():
            print(f"  {shape.name()} ({layers} layers): {served_by(shape)}")
        return 0
    try:
        bundle = resolve_bundle(a.bundle or m.ouro_bundle)
    except OuroError as exc:
        raise CannotRun(str(exc)) from exc
    manifest = bundle_manifest(bundle)
    print(f"bundle {bundle} @ {manifest['commit'][:12]}")
    probe, device_name, results = build_probe(bundle), "", []
    for shape, layers in shapes.items():
        name, result = measure(probe, a.device, shape, layers, micro_batch)
        device_name = name or device_name
        results.append(result)
    verdict = overall(results, a.device)
    print(report(results))
    out = a.out or WORK / f"{a.config}_{dt.datetime.now():%Y%m%d_%H%M%S}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "config": a.config, "model": str(m.path), "bundle": str(bundle), "tree_commit": manifest["commit"],
        "device": device_name, "window": window, "micro_batch": micro_batch, "tolerance": TOLERANCE,
        "at": dt.datetime.now().isoformat(timespec="seconds"), "verdict": verdict.value,
        "results": [asdict(r) for r in results],
    }  # fmt: skip
    out.write_text(json.dumps(record, indent=1) + "\n")
    on = f" on {device_name}" if device_name else ""
    print(
        f"ATTENTION GATE {verdict.value}{on}: {a.config}, bundle {bundle.name} @ {manifest['commit'][:12]}  ({out})"
    )
    return EXIT[verdict]


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--config",
        required=True,
        help="the config whose model, bundle, window and micro-batch are measured",
    )
    ap.add_argument(
        "--bundle",
        help="another bundle than the config's (a name or a path): one not installed yet, or the one before",
    )
    ap.add_argument(
        "--ubatch",
        type=int,
        help="another micro-batch than the config's: which cap on the rows passes (reference.yaml C3)",
    )
    ap.add_argument(
        "--shapes",
        action="store_true",
        help="print the model's shapes and which are covered; run nothing",
    )
    ap.add_argument(
        "--device",
        choices=["cuda", "cpu"],
        default="cuda",
        help="cpu proves the probe, not the card: no verdict",
    )
    ap.add_argument("--out", type=Path, help=f"the JSON record (default under {WORK})")
    return ap


def main() -> int:
    a = build_parser().parse_args()
    if a.ubatch is not None and a.ubatch < 1:
        print("NO VERDICT: --ubatch is at least 1")
        return EXIT[Verdict.NONE]
    try:
        return run(a)
    except CannotRun as exc:
        print(f"NO VERDICT: {exc}")
        return EXIT[Verdict.NONE]


if __name__ == "__main__":
    sys.exit(main())
