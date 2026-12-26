#!/usr/bin/env python3
"""Does a CUDA bundle's flash attention sum this config's keys without losing any? (2026-12-25)

    cd llmvp && .venv/bin/python llmvp.py --attention-gate --config <name> [--bundle <bundle>] [--ubatch N]
    cd llmvp && .venv/bin/python llmvp.py --attention-gate --config <name> --shapes      reads the headers, runs nothing

A machine with neither a compiler nor the bundle's tree (the 3060's) takes a probe built on one that has both:

    llmvp.py --attention-gate --build-probe <file> --bundle <its bundle, here> [--cxx-flags="<its recipe's>"]     here
    llmvp.py --attention-gate --config <name> --probe <file>                                                      there

llama.cpp's CUDA kernel for flash attention keeps the weighted sum of the values in half precision. With many query
rows one block sums every key, and past some tens of thousands of keys the small terms no longer count: the attention
comes out short (configs/reference.yaml, C1: the fault, the fix our trees carry, the shapes it covers). Whether a
config meets it depends on the model's head shape, the bundle, the window and the micro-batch, so this gate takes
those four from the config and measures the operation itself, without the model:

  shapes  each different attention in the model, from the GGUF header: key and value length, query and key heads (a
          card's part of them under tensor split), and how many keys one query can see (the window; a sliding
          window's size; for an architecture that picks its keys, the ones it picks);
  probe   attention_probe.cpp, compiled against the bundle's own libraries (it says for which build of which bundle, and
          one that is not this bundle's is refused), on the first card: V = 1, whose true
          answer is 1, and random V against a double-precision sum, at key counts up to the window and row counts
          up to the micro-batch, for uniform to peaked attention;
  gate    every output finite and within TOLERANCE of the truth.

An attention with a position bias (Inkling 2) goes to other kernels than one without: the probe gives the operation
the bias and the sink as that model's graph does, so what is measured is the kernel that serves it (since 2026-12-25;
until then it was NOT SERVED); our plain tree sums in float there too since 2026-12-26. NOT SERVED now means one of two things, and the line says which: the card has no flash
attention kernel for the shape, or the bundle's tree has no flash attention that takes a position bias.

Exit 0 PASSED · 1 FAILED or NOT SERVED · 2 no verdict (not a CUDA bundle, flash attention off, the probe did not run,
or --device cpu, which proves the probe and says nothing about the card).

What a card run measured is recorded in the bundle's own directory (<bundle>/attention_gate.json,
inference/attention_record.py), and a config does not boot without a pass there for its shapes on its cards (the
operator, 2026-12-25), or an error there no larger than the one it states it accepts (model.attention_error_accepted).
The verdict and the exit code are always the ordinary tolerance's; for a config that states an error the last line also
says whether the statement covers what was measured, so whether it boots. The whole run, every reading in it, goes to --out as well.

The card must have room for the operation (1 to 3 GiB): stop LLMVP first. It covers the text model. A drafter reads a
window of 2,048 keys; a vision encoder's attention has no mask and is not measured here (C1 lists its shapes).
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import shlex
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, replace
from enum import Enum
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:  # run as a script
    sys.path.insert(0, str(HERE.parent))
from inference.attention_record import (  # noqa: E402
    SPREADS,
    STATED_BY,
    TOLERANCE,
    CannotRun,
    Record,
    Shape,
    Standing,
    asked_of,
    has_cuda,
    standing,
)
from onboarding._gate import CUDA_LIBS, worker_env  # noqa: E402

PROBE_SOURCE = HERE / "attention_probe.cpp"
#: Probes and records: beside the expert packer's encoder, outside the repo.
WORK = Path.home() / "tmp" / "attention_gate"

#: The first key count probed; then it doubles up to the window.
FIRST_KEYS = 8192
#: The CUDA kernel's stride: the KV cache is read in whole blocks of this many keys (fattn-common.cuh).
KEY_STRIDE = 256

#: The (key, value) head shapes the kernel sums in float in our patched trees (upstream pull request #35767, and our
#: own 192/128). configs/reference.yaml C1 has the same list for people; tests/test_attention_gate.py holds the two
#: together. It decides no verdict: it says what a FAILED shape needs.
COVERED = ((64, 64), (128, 128), (192, 128), (256, 256))

#: The same for an attention with a position bias, which takes another kernel, fattn-tile.cuh (one row alone
#: fattn-vec.cuh, which sums in float on NVIDIA). CUDA has it at these two shapes only. Our plain tree sums them in
#: float since d6d55fda4 (2026-12-26); the streaming trees' bundles do not yet.
COVERED_WITH_BIAS = ((64, 64), (128, 128))


def covered(shape: Shape) -> bool:
    heads = (shape.key_length, shape.value_length)
    return heads in (COVERED_WITH_BIAS if shape.bias_reach else COVERED)


def kernel_of(shape: Shape) -> str:
    return "fattn-tile.cuh" if shape.bias_reach else "fattn-mma-f16.cuh"


def served_by(shape: Shape) -> str:
    """Who computes the shape in the trees our bundles are built from, for a reader; no verdict rests on it."""
    if covered(shape):
        return f"covered in our patched trees ({kernel_of(shape)})"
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

    @property
    def off(self) -> float:
        """The farthest from the truth, V = 1's and random V's."""
        return max(self.worst, self.rel_err)

    def within(self) -> bool:
        return self.off <= TOLERANCE


@dataclass(frozen=True)
class Result:
    shape: Shape
    layers: int
    verdict: Verdict
    why: str
    readings: tuple[Reading, ...] = ()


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


# ── the probe ────────────────────────────────────────────────────────────────


def bundle_manifest(bundle: Path) -> dict:
    """The manifest of a CUDA bundle whose sources a commit names."""
    manifest = json.loads((bundle / "manifest.json").read_text())
    if not has_cuda(bundle):
        raise CannotRun(
            f"{bundle.name} has no CUDA backend: the fault is CUDA's (Metal sums in float, reference.yaml C1)"
        )
    if manifest["dirty"]:
        raise CannotRun(
            f"{bundle.name} was built from uncommitted changes on {manifest['commit'][:12]}, so no commit has the "
            "headers of its libraries"
        )
    return manifest


#: What to do where no probe can be built, or the one at hand is not this bundle's.
ELSEWHERE = (
    "Build one on the machine that has the bundle's tree: llmvp.py --attention-gate --build-probe <file> --bundle "
    "<the bundle there> [--cxx-flags=...]; bring the file here and give --probe <file> (reference.yaml C2)"
)


def source_hash() -> str:
    """attention_probe.cpp as this gate knows it: a probe of another version answers other questions."""
    return hashlib.sha256(PROBE_SOURCE.read_bytes()).hexdigest()


def build_probe(
    bundle: Path,
    work: Path = WORK,
    out: Optional[Path] = None,
    flags: Sequence[str] = (),
) -> Path:
    """attention_probe.cpp compiled against ``bundle`` with the bundle's own compiler: its libraries, and the headers of
    the commit it was built from (its tree may have moved on). The bundle is only read. ``out`` and ``flags`` are for a
    bundle that runs on another machine: the file to bring there, and what the bundle's recipe adds to the compiler's
    command line (its manifest does not say, where the tree was taken as built)."""
    manifest = bundle_manifest(bundle)
    tree, commit = Path(manifest["tree"]), manifest["commit"]
    compiler = manifest["compilers"]["cxx"].split()[0]
    here = work / f"{bundle.name}-{commit[:12]}"
    if here.exists():
        shutil.rmtree(here)
    here.mkdir(parents=True)
    probe, lib = out or here / "attention_probe", bundle / "lib"
    probe.parent.mkdir(parents=True, exist_ok=True)
    said = {"COMMIT": commit, "BUILT": manifest["built"], "SOURCE": source_hash(), "FLAGS": shlex.join(flags)}  # fmt: skip
    cmd = [compiler, "-O2", "-std=c++17", *flags, *(f'-DPROBE_{k}="{v}"' for k, v in said.items()),
           "-I", str(here / "ggml" / "include"), str(PROBE_SOURCE), "-o", str(probe),
           "-L", str(lib), "-lggml", "-lggml-base", "-lggml-cpu", "-lggml-cuda", "-Wl,--allow-shlib-undefined"]  # fmt: skip
    try:
        headers = subprocess.run(
            ["git", "-C", str(tree), "archive", "--format=tar", commit, "ggml/include"],
            capture_output=True,
        )
        if headers.returncode != 0:
            raise CannotRun(
                f"{bundle.name}: {tree} does not give ggml/include at {commit[:12]}: "
                f"{headers.stderr.decode()[-300:].strip()}. {ELSEWHERE}"
            )
        subprocess.run(["tar", "-x", "-C", str(here)], input=headers.stdout, check=True)
        r = subprocess.run(cmd, capture_output=True, text=True)
    except FileNotFoundError as exc:
        raise CannotRun(
            f"this machine cannot build the probe: no {exc.filename or exc}. {ELSEWHERE}"
        ) from exc
    if r.returncode != 0:
        raise CannotRun(
            f"the probe does not compile against {bundle.name}: {r.stderr[-1500:]}"
        )
    return probe


def probe_env(bundle: Path) -> dict:
    """What the probe runs in: the libraries of the bundle it measures first, then the CUDA runtime's. It holds no path
    of its own, so one built elsewhere finds this machine's bundle."""
    return worker_env(LD_LIBRARY_PATH=f"{bundle / 'lib'}:{CUDA_LIBS}")


def check_probe(probe: Path, bundle: Path, manifest: Mapping[str, Any]) -> dict:
    """What the probe says it is; CannotRun unless it was built for this build of the bundle, from the source this gate
    has. The commit alone would not do: two builds of one commit differ by their machine.
    """
    try:
        r = subprocess.run(
            [str(probe), "identity"],
            capture_output=True,
            text=True,
            env=probe_env(bundle),
        )
    except OSError as exc:
        raise CannotRun(f"the probe {probe} does not run: {exc}. {ELSEWHERE}") from exc
    if r.returncode != 0:
        raise CannotRun(
            f"the probe {probe} does not run here: {r.stderr.strip()[-600:]}. A library or symbol this machine lacks "
            f"is a matter of the flags its bundle was built with (--cxx-flags). {ELSEWHERE}"
        )
    try:
        said = json.loads(r.stdout)
        was = (said["commit"], said["built"], said["source"])
    except (ValueError, KeyError, TypeError) as exc:
        raise CannotRun(
            f"{probe} does not say what it was built for: it is no probe of this gate's. {ELSEWHERE}"
        ) from exc
    if was[:2] != (manifest["commit"], manifest["built"]):
        raise CannotRun(
            f"the probe {probe} was built for another bundle: {str(was[0])[:12]}, built {was[1]}; {bundle.name} is "
            f"{manifest['commit'][:12]}, built {manifest['built']}. {ELSEWHERE}"
        )
    if was[2] != source_hash():
        raise CannotRun(
            f"the probe {probe} was built from another attention_probe.cpp than this checkout's. {ELSEWHERE}"
        )
    return said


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
        worst = max(readings, key=lambda x: x.off)
        why = (
            f"all {len(readings)} readings within {TOLERANCE}; the worst is {worst.off:.4f}, "
            f"at {worst.keys:,} keys and {worst.rows} rows"
        )
        return Result(shape, layers, Verdict.PASSED, why, tuple(readings))
    first = min(off, key=lambda x: (x.keys, x.rows))
    why = (
        f"{len(off)} of {len(readings)} readings off by more than {TOLERANCE}, "
        f"from {first.keys:,} keys and {first.rows} rows on"
    )
    return Result(shape, layers, Verdict.FAILED, why, tuple(readings))


def cells(readings: Sequence[Reading]) -> dict[tuple[int, int], float]:
    """(keys, rows) -> the farthest any output was from the truth, over the spreads: what the bundle's record keeps."""
    out: dict[tuple[int, int], float] = {}
    for x in readings:
        out[x.keys, x.rows] = max(x.off, out.get((x.keys, x.rows), 0.0))
    return out


def remedy(shape: Shape) -> str:
    """What a shape that failed on the card needs (reference.yaml C3)."""
    if covered(shape):
        return (
            f"{kernel_of(shape)} covers this shape in our patched trees: is this bundle built from one? "
            "(reference.yaml C1)"
        )
    return "the kernel does not cover this shape: extend it, or cap the rows until it is (reference.yaml C3)"


def measure(
    probe: Path,
    bundle: Path,
    device: str,
    shape: Shape,
    layers: int,
    micro_batch: int,
) -> tuple[str, Result]:
    """Run the probe for one shape: the device it named, and the result."""
    r = subprocess.run(
        probe_cmd(probe, device, shape, micro_batch),
        capture_output=True,
        text=True,
        env=probe_env(bundle),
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


def on_the_statement(stands: Standing, accepted: float, micro_batch: int) -> str:
    """What the error a config states it accepts comes to beside this run, on this card."""
    stated = f"{STATED_BY} {accepted}"
    measured = "" if stands.worst is None else f", measured {stands.worst:.4f}"
    if stands.lacks:
        return f"NOT ACCEPTED by the config: {stated}{measured}: refused at boot"
    if stands.beyond_tolerance:
        return f"ACCEPTED by the config: {stated}{measured}: it boots at up to {micro_batch} rows"
    return f"NOT NEEDED: {stated}: remove it, the ordinary {TOLERANCE} is met"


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
    try:
        asked = asked_of(m, a.ubatch)
    except OSError as exc:
        raise CannotRun(f"{a.config}: the model's header: {exc}") from exc
    shapes, window, micro_batch = asked.shapes, asked.window, asked.micro_batch
    print(
        f"{a.config}: {asked.architecture}, a stream's window {window:,}, micro-batch {micro_batch}"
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
    record = Record(bundle, manifest)  # one that does not read is said before the run
    probe = a.probe or build_probe(bundle)
    check_probe(probe, bundle, manifest)
    device_name, results = "", []
    for shape, layers in shapes.items():
        name, result = measure(probe, bundle, a.device, shape, layers, micro_batch)
        device_name = name or device_name
        results.append(result)
        if a.device == "cuda" and result.readings:
            # shape by shape: a run that breaks off keeps what it measured
            record.add(name, shape, cells(result.readings))
    verdict = overall(results, a.device)
    print(report(results))
    out = a.out or WORK / f"{a.config}_{dt.datetime.now():%Y%m%d_%H%M%S}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    whole = {
        "config": a.config, "model": str(m.path), "bundle": str(bundle), "tree_commit": manifest["commit"],
        "device": device_name, "window": window, "micro_batch": micro_batch, "tolerance": TOLERANCE,
        "at": dt.datetime.now().isoformat(timespec="seconds"), "verdict": verdict.value,
        "results": [asdict(r) for r in results],
    }  # fmt: skip
    out.write_text(json.dumps(whole, indent=1) + "\n")
    on = f" on {device_name}" if device_name else ""
    if a.device == "cuda" and any(r.readings for r in results):
        print(f"recorded in {record.path}, where the boot looks")
    says = ""
    accepted = m.attention_error_accepted
    if a.device == "cuda" and accepted is not None:
        # held to the record as the boot holds it
        stands = standing(record, {device_name: 0}, shapes, micro_batch, accepted)
        says = f"; {on_the_statement(stands, accepted, micro_batch)}"
    print(
        f"ATTENTION GATE {verdict.value}{on}: {a.config}, bundle {bundle.name} @ {manifest['commit'][:12]}  "
        f"({out}){says}"
    )
    return EXIT[verdict]


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--config",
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
        "--build-probe",
        type=Path,
        metavar="FILE",
        help="build the probe for --bundle into FILE and run nothing: for a machine that has the bundle and no compiler",
    )
    ap.add_argument(
        "--cxx-flags",
        default="",
        help="with --build-probe: what the bundle's recipe adds to the compiler's command line, in one argument "
        '(--cxx-flags="-fno-math-errno -include ouro_llama/shim/glibc_compat.h" for the 3060)',
    )
    ap.add_argument(
        "--probe",
        type=Path,
        metavar="FILE",
        help="run this probe, built elsewhere with --build-probe for the bundle this machine has",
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
    ap.add_argument(
        "--out", type=Path, help=f"the whole run as JSON (default under {WORK})"
    )
    return ap


def build_for_another_machine(name: str, out: Path, flags: str) -> int:
    from ouro_llama._lib import OuroError, resolve_bundle

    try:
        bundle = resolve_bundle(name)
    except OuroError as exc:
        raise CannotRun(str(exc)) from exc
    manifest = bundle_manifest(bundle)
    probe = build_probe(bundle, out=out, flags=shlex.split(flags))
    check_probe(probe, bundle, manifest)
    print(
        f"{probe}: the probe for {bundle.name} @ {manifest['commit'][:12]}, built {manifest['built']}. On the machine "
        f"that has that bundle: llmvp.py --attention-gate --config <cfg> --probe <this file>"
    )
    return 0


def main() -> int:
    ap = build_parser()
    a = ap.parse_args()
    if a.build_probe:
        if not a.bundle or a.config or a.probe:
            ap.error("--build-probe takes --bundle, and neither --config nor --probe")
    elif not a.config:
        ap.error("--config is required (or --build-probe with --bundle)")
    elif a.cxx_flags:
        ap.error("--cxx-flags goes with --build-probe")
    if a.ubatch is not None and a.ubatch < 1:
        print("NO VERDICT: --ubatch is at least 1")
        return EXIT[Verdict.NONE]
    try:
        if a.build_probe:
            return build_for_another_machine(a.bundle, a.build_probe, a.cxx_flags)
        return run(a)
    except CannotRun as exc:
        print(f"NO VERDICT: {exc}")
        return EXIT[Verdict.NONE]


if __name__ == "__main__":
    sys.exit(main())
