#!/usr/bin/env python3
"""Weight soups of checkpoints that share an ancestor (§25c): the uniform average of N fp32 HF checkpoints, and
the distances that say whether averaging can do anything.

    python dev/rock_olmo/soup.py build --out DIR NAME=DIR NAME=DIR ...
    python dev/rock_olmo/soup.py distances --anchor DIR NAME=DIR NAME=DIR ...

`build` writes model.safetensors (fp32) plus the first ingredient's config and tokenizer files, and soup.json
naming the ingredients. Every ingredient must carry the same tensor names, shapes and dtypes, or it refuses: a
soup of mismatched models is not an average of anything.

`distances` reports each ingredient's distance from the anchor (for an anneal: how far the anneal moved it),
each ingredient's distance from the mean, and every pair's distance, all as global L2 norms over every tensor.
Averaging can only remove what the ingredients do not share, so a pair distance that is small against the
anchor distance says the soup will sit where the ingredients already are.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file

WEIGHTS = "model.safetensors"
COPY = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")


def _weights(d: str) -> str:
    p = os.path.join(d, WEIGHTS)
    if not os.path.isfile(p):
        raise SystemExit(f"{d}: no {WEIGHTS} (sharded checkpoints are not supported)")
    return p


def _specs(specs: list[str]) -> list[tuple[str, str]]:
    out = []
    for s in specs:
        name, sep, path = s.partition("=")
        if not sep or not name or not path:
            raise SystemExit(f"ingredient {s!r}: give NAME=DIR")
        out.append((name, os.path.expanduser(path)))
    if len({n for n, _ in out}) != len(out):
        raise SystemExit("ingredient names must be distinct")
    return out


def _open_all(paths: list[str]):
    handles = [safe_open(_weights(p), "pt") for p in paths]
    keys = [sorted(h.keys()) for h in handles]
    if any(k != keys[0] for k in keys[1:]):
        raise SystemExit("the ingredients do not carry the same tensor names")
    return handles, keys[0]


def _check(name: str, tensors: list[torch.Tensor]) -> None:
    t0 = tensors[0]
    for t in tensors[1:]:
        if t.shape != t0.shape or t.dtype != t0.dtype:
            raise SystemExit(f"{name}: shape / dtype mismatch ({tuple(t0.shape)} {t0.dtype} vs {tuple(t.shape)} {t.dtype})")


def build(out: str, ingredients: list[tuple[str, str]]) -> dict:
    if len(ingredients) < 2:
        raise SystemExit("a soup needs at least two ingredients")
    if os.path.exists(os.path.join(out, WEIGHTS)):
        raise SystemExit(f"{out} already holds {WEIGHTS}: refusing to overwrite")
    handles, keys = _open_all([p for _, p in ingredients])
    soup = {}
    for k in keys:
        ts = [h.get_tensor(k) for h in handles]
        _check(k, ts)
        acc = torch.zeros_like(ts[0], dtype=torch.float64)
        for t in ts:
            acc += t.double()
        soup[k] = (acc / len(ts)).to(ts[0].dtype).contiguous()
    os.makedirs(out, exist_ok=True)
    save_file(soup, os.path.join(out, WEIGHTS), metadata={"format": "pt"})
    for f in COPY:
        src = next((os.path.join(p, f) for _, p in ingredients if os.path.isfile(os.path.join(p, f))), None)
        if src:
            shutil.copy2(src, os.path.join(out, f))
    manifest = {"kind": "uniform soup", "ingredients": [{"name": n, "path": p} for n, p in ingredients],
                "tensors": len(keys), "git": _git()}  # fmt: skip
    json.dump(manifest, open(os.path.join(out, "soup.json"), "w"), indent=1)
    return manifest


def distances(anchor: str, ingredients: list[tuple[str, str]]) -> dict:
    names = [n for n, _ in ingredients]
    handles, keys = _open_all([p for _, p in ingredients] + [anchor])
    n = len(names)
    to_anchor = [0.0] * n
    to_mean = [0.0] * n
    pair = [[0.0] * n for _ in range(n)]
    for k in keys:
        ts = [h.get_tensor(k).double() for h in handles]
        _check(k, ts)
        a, xs = ts[-1], ts[:-1]
        mean = sum(xs) / n
        for i in range(n):
            to_anchor[i] += float(((xs[i] - a) ** 2).sum())
            to_mean[i] += float(((xs[i] - mean) ** 2).sum())
            for j in range(i + 1, n):
                pair[i][j] += float(((xs[i] - xs[j]) ** 2).sum())
    out = {
        "anchor": anchor,
        "to_anchor": {names[i]: math.sqrt(to_anchor[i]) for i in range(n)},
        "to_mean": {names[i]: math.sqrt(to_mean[i]) for i in range(n)},
        "pairs": {f"{names[i]}-{names[j]}": math.sqrt(pair[i][j]) for i in range(n) for j in range(i + 1, n)},
    }
    return out


def _git() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              cwd=os.path.dirname(os.path.abspath(__file__))).stdout.strip()  # fmt: skip
    except OSError:
        return ""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out", required=True)
    b.add_argument("ingredients", nargs="+")
    d = sub.add_parser("distances")
    d.add_argument("--anchor", required=True)
    d.add_argument("--json", default="")
    d.add_argument("ingredients", nargs="+")
    a = ap.parse_args()
    if a.cmd == "build":
        m = build(os.path.expanduser(a.out), _specs(a.ingredients))
        print(f"soup of {len(m['ingredients'])} ({', '.join(i['name'] for i in m['ingredients'])}) -> {a.out}")
        return 0
    r = distances(os.path.expanduser(a.anchor), _specs(a.ingredients))
    ref = sum(r["to_anchor"].values()) / len(r["to_anchor"])
    print(f"anchor {a.anchor}; mean distance to it {ref:.4f} (= 1.00 below)")
    for k in r["to_anchor"]:
        print(f"  {k:6} to anchor {r['to_anchor'][k] / ref:.3f}   to mean {r['to_mean'][k] / ref:.3f}")
    for k, v in r["pairs"].items():
        print(f"  {k:12} {v / ref:.3f}")
    if a.json:
        json.dump(r, open(a.json, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
