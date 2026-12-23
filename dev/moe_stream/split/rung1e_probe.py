#!/usr/bin/env python3
"""Rung 1e, the trained predictor: linear probes on the router's input, against the free lookahead (rung 1e_devices.py bounds what they are worth).

    rung1e_probe.py --inputs DIR --router router.bin --out F.json [--rank 1024]

DIR holds routing_reader's files (--dump B1,B2,...: <name>.input, .guesses, .routing). A probe maps a source layer's router input to a
later layer's 384 router choices: ridge regression, on the input scaled to unit size, of the eight chosen experts (1 or 0), its answer the best eight. The input goes through a
smaller basis: the leading ``rank`` directions of the training inputs. Held out across texts: the texts' groups (rung1d.GROUPS) are cut in
folds, and a text is scored by probes that saw no text of its group. ``free`` is the lookahead without training, the later layer's own router applied to
the same input; ``both`` gives the ridge the free scores as well.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import rung1d as D

DEPTHS = (1, 2, 3, 5, 8, 12, 20)
NEXT = (0, 1, 2, 4, 8)  # from the last source layer: the next token's first layers


def read(folder: Path, name: str, sources: list) -> tuple:
    head = np.fromfile(folder / f"{name}.routing", np.int32, 5)
    n, n_l, k = (int(v) for v in head[1:4])
    ids = np.fromfile(folder / f"{name}.routing", np.int16, offset=24 + 4 * n_l).reshape(n, n_l, k)  # fmt: skip
    x = np.fromfile(folder / f"{name}.input", np.float16).reshape(n, len(sources), -1)
    return ids, x


def right(score: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """[8]: how often the guess of each rank is one of the eight."""
    top = np.argpartition(-score, 8, axis=1)[:, :8]
    order = np.argsort(-np.take_along_axis(score, top, 1), axis=1)
    top = np.take_along_axis(top, order, 1)
    return (top[:, :, None] == ids[:, None, :]).any(2).mean(0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--router", type=Path, required=True)
    ap.add_argument("--sources", default="4,16,32,48,60,69")
    ap.add_argument("--rank", type=int, default=1024)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    sources = [int(v) for v in a.sources.split(",")]
    names = [n for n in D.GROUPS if (a.inputs / f"{n}.input").exists() and (a.inputs / f"{n}.routing").exists()]  # fmt: skip
    data = {n: read(a.inputs, n, sources) for n in names}
    n_l, n_e, dim = (int(v) for v in np.fromfile(a.router, np.int32, 3))
    blocks = np.fromfile(a.router, np.int32, n_l, offset=12).tolist()
    stride = 4 * (dim + n_e + n_e * dim)

    def layer(i):
        raw = np.fromfile(a.router, np.float32, stride // 4, offset=12 + 4 * n_l + i * stride)  # fmt: skip
        return raw[:dim], raw[dim : dim + n_e], raw[dim + n_e :].reshape(n_e, dim)

    groups = list(dict.fromkeys(D.GROUPS[n] for n in names))
    rng = np.random.default_rng(1)
    fold_of = {g: i % a.folds for i, g in enumerate(rng.permutation(groups).tolist())}
    rows = []
    for si, src in enumerate(sources):
        at = blocks.index(src)
        norm = layer(at)[0]
        xs = {}
        for n in names:
            u = data[n][1][:, si].astype(np.float32) / norm
            xs[n] = u / np.sqrt((u * u).mean(1, keepdims=True))
        targets = [(d, at + d, 0) for d in DEPTHS if at + d < n_l]
        if src == blocks[-1]:
            targets = [(f"next token, layer {j + 1}", j, 1) for j in NEXT]
        got: dict = {(t[0], how): {} for t in targets for how in ("free", "probe", "both")}  # fmt: skip
        for fold in range(a.folds):
            train = [n for n in names if fold_of[D.GROUPS[n]] != fold]
            test = [n for n in names if fold_of[D.GROUPS[n]] == fold]
            if not test:
                continue
            x = np.concatenate([xs[n] for n in train])
            mean = x.mean(0)
            cov = (x - mean).T @ (x - mean) / len(x)
            val, vec = np.linalg.eigh(cov)
            keep = np.argsort(-val)[: a.rank]
            basis = (vec[:, keep] / np.sqrt(np.maximum(val[keep], 0) + 1e-3 * val[keep].mean())).astype(np.float32)  # fmt: skip
            z = {n: (xs[n] - mean) @ basis for n in names}
            for label, to, shift in targets:
                _, bias, gate = layer(to)

                def free(n):
                    return 1.0 / (1.0 + np.exp(-(xs[n] @ gate.T))) + bias  # noqa: B023

                fs = {n: free(n) for n in names}

                def cut(m, n):  # the rows whose target exists: the next token's experts are the row after
                    return m[: len(m) - shift] if shift else m  # noqa: B023

                y = []
                for n in train:
                    ids = data[n][0][shift:, to]
                    hot = np.zeros((len(ids), n_e), np.float32)
                    np.put_along_axis(hot, ids.astype(np.int64), 1.0, 1)
                    y.append(hot)
                y = np.concatenate(y)
                y0 = y.mean(0)
                for how in ("probe", "both"):

                    def feats(n):
                        f = cut(z[n], n)
                        if how == "both":  # noqa: B023
                            g = cut(fs[n], n)  # noqa: B023
                            f = np.concatenate([f, 3.0 * (g - f_mean) / f_std], 1)  # noqa: B023
                        return f

                    if how == "both":
                        g = np.concatenate([cut(fs[n], n) for n in train])
                        f_mean, f_std = g.mean(0), g.std(0) + 1e-6
                    f = np.concatenate([feats(n) for n in train])
                    gram = f.T @ f + 0.03 * len(f) * np.eye(f.shape[1], dtype=np.float32)  # fmt: skip
                    w = np.linalg.solve(gram, f.T @ (y - y0))
                    for n in test:
                        got[(label, how)][n] = right(feats(n) @ w + y0, data[n][0][shift:, to])  # fmt: skip
                for n in test:
                    got[(label, "free")][n] = right(cut(fs[n], n), data[n][0][shift:, to])
        for (label, how), by in got.items():
            v = np.mean(list(by.values()), axis=0)
            rows.append({"from": src, "to": label, "how": how, "right": float(v.mean()), "by rank": v.tolist()})  # fmt: skip
        for label, *_ in targets:
            line = {r["how"]: r for r in rows if r["from"] == src and r["to"] == label}
            print(f"from layer {src}, {label} ahead: " + "; ".join(f"{h} {100 * line[h]['right']:.1f} % (first {100 * line[h]['by rank'][0]:.0f})" for h in ("free", "probe", "both")), flush=True)  # fmt: skip
        a.out.write_text(json.dumps(rows, indent=1) + "\n")
    print(f"\n{len(names)} texts, {sum(len(v[0]) for v in data.values())} tokens, {len(groups)} groups; means over the source layers\n")  # fmt: skip
    print("| ahead | source layers | free | probe | both | free, first guess | both, first guess |\n|---|---|---|---|---|---|---|")  # fmt: skip
    for label in dict.fromkeys(r["to"] for r in rows):
        by = {h: [r for r in rows if r["to"] == label and r["how"] == h] for h in ("free", "probe", "both")}  # fmt: skip
        mean = {h: 100 * np.mean([r["right"] for r in v]) for h, v in by.items()}
        one = {h: 100 * np.mean([r["by rank"][0] for r in v]) for h, v in by.items()}
        print(f"| {label} | {len(by['free'])} | {mean['free']:.0f} % | {mean['probe']:.0f} % | {mean['both']:.0f} % | {one['free']:.0f} % | {one['both']:.0f} % |")  # fmt: skip


if __name__ == "__main__":
    main()
