#!/usr/bin/env python3
"""Rung 1e, the shape that is built: a member whose set follows the text by swaps inside a layer (FOLLOW.md).

    rung1e_follow.py grid  --logs DIR --model GGUF [--out F.txt]                  the constants, held out across texts
    rung1e_follow.py check --logs DIR --placement P.json --test BIN [--texts a,b]    the tree's choice against this one

``Follow`` is the choice in Python: the expert dropped when its swap is named, the new one held one stretch later. The tree's is
src/llama-moe-follow.cpp; ``check`` runs its test-moe-follow on rung 1d's texts and compares every swap.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

import placement as P
import rung1d as D
import rung1e as E


class Follow:
    """placement.simulate's ``move``. events: which uses count (the card misses of a replay without a member)."""

    def __init__(self, log, events, held, prior, every=16, half=512, weight=256.0, margin=1.0, most=256, within=True, in_file=None):  # fmt: skip
        self.log, self.events, self.held = log, events, held.copy()
        self.prior, self.every, self.fade = weight * prior, every, 0.5 ** (every / half)
        self.margin, self.most, self.within = margin, most, within
        self.can = np.ones(held.shape, bool) if in_file is None else in_file  # what the member's file holds
        self.n_l, self.n_e = prior.shape
        self.seen = np.zeros(prior.shape)
        self.coming: list = []
        self.named: list = []  # (token, layer index, out, in)
        self.li = np.tile(np.arange(self.n_l), log.n_tokens)

    def __call__(self, record: int, li: int, state) -> None:
        t = record // self.n_l
        if li or t == 0 or t % self.every:
            return
        for layer, expert in self.coming:
            self.held[layer, expert] = True
            state.held[layer].add(expert)
        rows = slice((t - self.every) * self.n_l, t * self.n_l)
        key = (self.li[rows][:, None] * self.n_e + self.log.ids[rows])[self.events[rows]]
        self.seen = self.seen * self.fade + np.bincount(key, minlength=self.seen.size).reshape(self.seen.shape)  # fmt: skip
        swaps = self.choose(self.prior + self.seen)
        for _, la, ea, lo, eo in swaps:
            self.held[lo, eo] = False
            state.held[lo].discard(eo)
            self.named.append((t, lo, eo, ea))
        self.coming = [(la, ea) for _, la, ea, _, _ in swaps]

    def choose(self, score: np.ndarray) -> list:
        """(gain, layer in, expert in, layer out, expert out), the largest gains first."""
        out = []
        if self.within:
            for i in range(self.n_l):
                has, lacks = np.flatnonzero(self.held[i]), np.flatnonzero(~self.held[i] & self.can[i])
                worst = has[np.argsort(score[i, has], kind="stable")]
                best = lacks[np.argsort(-score[i, lacks], kind="stable")]
                n = min(len(worst), len(best))
                gain = score[i, best[:n]] - score[i, worst[:n]]
                out += [(float(gain[j]), i, int(best[j]), i, int(worst[j])) for j in range(int((gain > self.margin).sum()))]  # fmt: skip
        else:
            flat = score.ravel()
            has, lacks = np.flatnonzero(self.held), np.flatnonzero(~self.held & self.can)
            worst = has[np.argsort(flat[has], kind="stable")]
            best = lacks[np.argsort(-flat[lacks], kind="stable")][: len(worst)]
            gain = flat[best] - flat[worst[: len(best)]]
            out = [(float(gain[j]), *divmod(int(best[j]), self.n_e), *divmod(int(worst[j]), self.n_e)) for j in range(int((gain > self.margin).sum()))]  # fmt: skip
        out.sort(key=lambda v: -v[0])
        return out[: self.most]


GRID = {
    "static": None,
    "as built": {},
    "any layer for any other": {"within": False},
    "every 8": {"every": 8},
    "every 32": {"every": 32},
    "prior 64 tokens": {"weight": 64.0},
    "prior 512": {"weight": 512.0},
    "half-life 256": {"half": 256},
    "half-life 1024": {"half": 1024},
    "margin 0.5": {"margin": 0.5},
    "margin 2": {"margin": 2.0},
    "at most 128 a stretch": {"most": 128},
    "ranked by uses": {"uses": True},
}


def replay(job) -> tuple:
    path, start, prior, spec = job
    log = P.read_routing(path)
    move = None
    if spec is not None:
        spec = dict(spec)
        if spec.pop("uses", False):
            events = np.ones(log.ids.shape, bool)
        else:
            events = P.simulate(log, D.SLOTS, keep_loaded=True).loaded
        move = Follow(log, events, E.held_matrix(start, prior.shape), prior, **spec)
    rep = P.simulate(log, D.SLOTS, remote=start, ram_slots=D.RAM_SLOTS, move=move)
    ms = D.WINDOW["t0_ms"] + D.layer_ms(rep.loads, rep.remote).reshape(-1, len(log.layers)).sum(1)  # fmt: skip
    return float(ms.mean()), float(ms[:256].mean()), float(rep.remote.mean() / log.n_used), len(move.named) / log.n_tokens if move else 0.0  # fmt: skip


def cmd_grid(a) -> None:
    cost = P.read_model(a.model).expert_bytes()
    with ProcessPoolExecutor(a.workers) as pool:
        tables = E.load_tables(pool, a.logs)
        keys, jobs = [], []
        for n in tables:
            others = E.others_of(tables, n)
            groups = len({D.GROUPS[m] for m in others})
            by = {s: {k: t[s] for k, t in tables.items()} for s in ("misses", "uses")}
            prior = {s: E.table_matrix(D.pooled(by[s], others, cost)) / groups for s in by}
            start = D.rank(by["misses"], others, cost)
            for arm, spec in GRID.items():
                keys.append((n, arm))
                jobs.append((a.logs / f"{n}.routing", start, prior["uses" if spec and spec.get("uses") else "misses"], spec))  # fmt: skip
        got = dict(zip(keys, pool.map(replay, jobs)))
    turns = [n for n in tables if D.GROUPS[n] in D.MISSION]
    rest = [n for n in tables if n not in turns]

    def gain(arm, texts, i=0):
        mean = [E.group_mean({n: got[(n, k)][i] for n in texts}) for k in ("static", arm)]
        return 1000 / mean[1], 100 * (mean[0] / mean[1] - 1)

    lines = ["| variant | all texts, tok/s | gain | MiMo's own turns | gain | their first 256 tokens | other text, gain | uses held | swaps a token |", "|" + "---|" * 9]  # fmt: skip
    for arm in GRID:
        (x, gx), (t, gt) = gain(arm, tables), gain(arm, turns)
        held, swaps = (E.group_mean({n: got[(n, arm)][i] for n in tables}) for i in (2, 3))
        lines.append(f"| {arm} | {x:.2f} | {gx:+.1f} % | {t:.2f} | {gt:+.1f} % | {gain(arm, turns, 1)[1]:+.1f} % | {gain(arm, rest)[1]:+.1f} % | {100 * held:.0f} % | {swaps:.1f} |")  # fmt: skip
    print("\n".join(lines))
    if a.out:
        a.out.write_text("\n".join(lines) + "\n")


def named_by(path: Path, held: dict, prior: np.ndarray, in_file: dict | None) -> list:
    log = P.read_routing(path)
    events = P.simulate(log, D.SLOTS, keep_loaded=True).loaded
    move = Follow(log, events, E.held_matrix(held, prior.shape), prior, in_file=None if in_file is None else E.held_matrix(in_file, prior.shape))  # fmt: skip
    P.simulate(log, D.SLOTS, remote=held, move=move)
    return [(t, log.layers[i], out, into) for t, i, out, into in move.named]


def cmd_check(a) -> int:
    doc = json.loads(a.placement.read_text())
    held = D.held_of(a.placement)
    table = doc["follow"]["misses"]
    prior = np.array([table[str(b)] for b in sorted(held)])
    files = P.file_layers(doc)
    in_file = {int(b): v for b, v in files[0].items()} if files else None
    names = a.texts.split(",") if a.texts else D.available(a.logs)
    paths = [a.logs / f"{n}.routing" for n in names]
    with ProcessPoolExecutor(a.workers) as pool:
        mine = list(pool.map(partial(named_by, held=held, prior=prior, in_file=in_file), paths))
    bad = 0
    for n, path, want in zip(names, paths, mine):
        said = subprocess.run([str(a.test), str(a.placement), str(path), str(D.SLOTS)], capture_output=True, text=True, check=True).stdout  # fmt: skip
        got = [tuple(int(v) for v in line.split()) for line in said.splitlines()]
        same = got == want
        bad += not same
        print(f"{n}: {len(want)} swaps, " + ("the same" if same else f"NOT the same ({len(got)}; first difference {next((i for i, (x, y) in enumerate(zip(got, want)) if x != y), min(len(got), len(want)))})"))  # fmt: skip
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("what", choices=("grid", "check"))
    ap.add_argument("--logs", type=Path, required=True)
    ap.add_argument("--model", type=Path)
    ap.add_argument("--placement", type=Path)
    ap.add_argument("--test", type=Path, help="the tree's test-moe-follow")
    ap.add_argument("--texts", default="")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    return cmd_check(a) if a.what == "check" else cmd_grid(a) or 0


if __name__ == "__main__":
    raise SystemExit(main())
