#!/usr/bin/env python3
"""A type file (types/) against a trunk's headers: which rule each always-on tensor takes, and what each role will weigh. No weight is read.

    type_rules.py --trunk PART1 --types FILE [--types FILE ...] [--bin DIR]

PASSED: every tensor is named by exactly ONE rule, every rule but the experts' names a tensor, each type fits its tensor's columns, and what llama-quantize never touches
(one dimension, norms, routers, convolution kernels, an indexer) is named with the type it has. So the file says everything that will come out, and make_trunk.py holds
llama-quantize to it. A file with a last line `.*=...` (MiMo's) fails here and still works there: the first match wins and what is left alone is not said.
--bin: the streaming tree's build/bin. llama-quantize's own --dry-run is asked too, on a file that has the trunk's headers and no bytes (sparse), and must say the same types.
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "llmvp"))

from onboarding.gguf_geometry import GGML  # noqa: E402

#: name -> (columns a block, bytes a block), and ggml's number -> name
SIZES = {name.lower(): (per, size) for name, per, size in GGML.values()}
NAMES = {number: name.lower() for number, (name, _, _) in GGML.items()}
EXPERTS = "_exps"
#: What llama-quantize keeps whatever it is told (tensor_allows_quantization in the tree's src/llama-quant.cpp), beside every tensor of one dimension
KEPT = re.compile(
    r"_norm\.weight|ffn_gate_inp\.weight|ssm_conv1d|indexer\.(attn_k|attn_q_b|proj)|exp_probs_b|(?<!weight)$"
)


class Rule(NamedTuple):
    pattern: str
    type: str


@dataclasses.dataclass
class Role:
    """What one rule names."""

    rule: Rule
    tensors: int = 0
    before: int = 0
    after: int = 0


@dataclasses.dataclass
class Placed:
    roles: list[Role]
    types: dict[str, str]  # tensor -> the type its first rule says
    faults: list[str]

    def hold(self, made: dict[str, int]) -> None:
        """``made``: tensor -> the ggml type that came out. Of a file with faults only what it says is known: nothing is held."""
        if self.faults:
            return
        for name, want in self.types.items():
            got = NAMES.get(made[name], str(made[name]))
            if got != want:
                sys.exit(
                    f"{name}: the type file says {want}, llama-quantize made {got}"
                )


def read(path: Path) -> list[Rule]:
    rules = []
    for word in path.read_text().split():  # llama-quantize reads words too
        pattern, _, kind = word.partition("=")
        if kind.lower() not in SIZES:
            sys.exit(f"{path}: {word}: no type {kind!r}")
        rules.append(Rule(pattern.lower(), kind.lower()))
    return rules


def n_bytes(ne: tuple, kind: str) -> int:
    per, size = SIZES[kind]
    n = 1
    for d in ne:
        n *= d
    return n // per * size


def place(rules: list[Rule], tensors: list) -> Placed:
    """``tensors``: (name, shape, ggml type) of the always-on part."""
    roles, types, faults = [Role(r) for r in rules], {}, []
    for name, ne, number in tensors:
        has = NAMES[number]
        hits = [role for role in roles if re.search(role.rule.pattern, name)]
        if not hits:
            faults.append(f"{name}: no rule")
            continue
        if len(hits) > 1:
            faults.append(
                f"{name}: {len(hits)} rules: {', '.join(h.rule.pattern for h in hits)}"
            )
        role = hits[0]
        want = types[name] = role.rule.type
        if want != has and (len(ne) < 2 or KEPT.search(name)):
            faults.append(f"{name}: stays {has}, whatever the file says ({want})")
            want = has
        elif ne[0] % SIZES[want][0]:
            faults.append(
                f"{name}: {ne[0]} columns do not make blocks of {SIZES[want][0]}, which {want} needs"
            )
        role.tensors += 1
        role.before += n_bytes(ne, has)
        role.after += n_bytes(ne, want)
    faults += [
        f"{r.rule.pattern}: names no tensor"
        for r in roles
        if not r.tensors and EXPERTS not in r.rule.pattern
    ]
    return Placed(roles, types, faults)


def dry_run(
    tool: Path, types: Path, parts: list, placed: Placed, into: Path
) -> list[str]:
    """Where llama-quantize --dry-run says another type, over the trunk's headers on a sparse file."""
    import make_trunk as M

    first = M.header(parts[0])
    kv, n = M.plain(first.kv, first.kv_count)
    stub = into / "headers.gguf"
    M.write(
        stub,
        n,
        kv,
        [(t.info, t.extent, None, 0) for p in parts for t in M.header(p).tensors],
    )
    env = {
        **os.environ,
        "LD_LIBRARY_PATH": str(tool.parent),
        "CUDA_VISIBLE_DEVICES": "",
    }
    cmd = [
        tool,
        "--dry-run",
        "--allow-requantize",
        "--tensor-type-file",
        types,
        stub,
        "Q6_K",
    ]
    r = subprocess.run(
        list(map(str, cmd)), env=env, capture_output=True, text=True, errors="replace"
    )
    said = {}
    for name, has, to in re.findall(
        r"\] (\S+) +- \[[^\]]*\], type = +(\w+), +size = [^\n]*?(?:\((\w+)\))?\n",
        r.stdout + r.stderr,
    ):
        said[name] = (to or has).lower()
    if r.returncode or set(said) != set(placed.types):
        return [
            f"llama-quantize --dry-run: exit {r.returncode}, {len(said)} of {len(placed.types)} tensors: {(r.stdout + r.stderr)[-600:]}"
        ]
    return [
        f"{t}: the file says {w}, llama-quantize --dry-run {said[t]}"
        for t, w in placed.types.items()
        if said[t] != w
    ]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--trunk", type=Path, required=True, help="its first part")
    ap.add_argument("--types", type=Path, action="append", required=True)
    ap.add_argument("--bin", type=Path)
    a = ap.parse_args()
    from inference.gguf_sizes import split_parts

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import make_trunk as M

    parts = [Path(p) for p in split_parts(str(a.trunk))]
    tensors = [
        (t.name, t.ne, t.type)
        for p in parts
        for t in M.header(p).tensors
        if t.layer is None
    ]
    failed = False
    for file in a.types:
        placed = place(read(file), tensors)
        faults = list(placed.faults)
        if a.bin:
            with tempfile.TemporaryDirectory() as d:
                faults += dry_run(
                    a.bin / "llama-quantize", file, parts, placed, Path(d)
                )
        print(
            f"\n{file.name}: {len(tensors)} always-on tensors\n{'GB now':>8} {'GB then':>8} {'tensors':>8}  rule"
        )
        for r in placed.roles:
            if r.tensors:
                print(
                    f"{r.before / 1e9:8.3f} {r.after / 1e9:8.3f} {r.tensors:8}  {r.rule.pattern} = {r.rule.type}"
                )
        print(
            f"{sum(r.before for r in placed.roles) / 1e9:8.3f} {sum(r.after for r in placed.roles) / 1e9:8.3f} {sum(r.tensors for r in placed.roles):8}  all"
        )
        print(
            "PASSED: every tensor by one rule"
            + (", and llama-quantize agrees" if a.bin else "")
            if not faults
            else "FAILED"
        )
        for f in faults[:20]:
            print("  " + f)
        if len(faults) > 20:
            print(f"  and {len(faults) - 20} more")
        failed |= bool(faults)
    sys.exit(failed)


if __name__ == "__main__":
    main()
