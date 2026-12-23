#!/usr/bin/env python3
"""Rung 1h: a first placement from a stock calibration pass, for a model with no routing logger. llama-imatrix's use counts
(<matrix>.experts.tsv, a line a layer: the block, then the uses of each expert) ranked as they are, scored with rung 1d's replay.

    rung1h.py score   --logs DIR --model GGUF --counts DIR --out F.json   every arm on every text it was not ranked on
    rung1h.py follow  --logs DIR --model GGUF --counts DIR                the public counts as what a set that follows starts from
    rung1h.py agree   --logs DIR --counts DIR                             the counts against routing_reader's, on the shared texts
    rung1h.py exact   --reader DIR --counts DIR                           the same tokens in the same chunks (routing_reader --chunk 512)

The matrix's texts are the shipped placement's fifteen, so its arms are scored on TESTS only; three of those share a text group with
a ranked one (NEAR). The public file is held out everywhere.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import placement as P
import rung1d as D
import rung1e as E
import rung1e_follow as F

SAVES = ("at_48", "at_96", "at_144", "at_192")
NEAR = ("lean_prose2", "lean_code2", "mineral_long")


def read_counts(path: Path, used: int = 8) -> dict:
    """{block: uses a token of each expert}; refuses a layer whose counts are not whole tokens of ``used`` different experts."""
    out, tokens = {}, set()
    for line in path.read_text().splitlines():
        block, *n = map(int, line.split("\t"))
        n = np.array(n)
        t, rest = divmod(int(n.sum()), used)
        if rest or n.max() > t or n.min() < 0:
            raise ValueError(
                f"{path}: block {block}: not {used} different experts a token"
            )
        tokens.add(t)
        out[block] = n / t
    if len(tokens) != 1:
        raise ValueError(f"{path}: the layers saw {sorted(tokens)} tokens")
    return out


def tokens_of(path: Path, used: int = 8) -> int:
    return sum(map(int, path.read_text().splitlines()[0].split("\t")[1:])) // used


def raw_uses(path: Path) -> tuple[np.ndarray, list]:
    """[tokens, layers, used] of a whole reader file, the prompt too."""
    head = np.fromfile(path, np.int32, 6)
    blocks = np.fromfile(path, np.int32, head[2], offset=24)
    ids = np.fromfile(path, np.int16, offset=24 + 4 * int(head[2]))
    return ids.reshape(head[1], head[2], head[3]), [int(b) for b in blocks]


def count(ids: np.ndarray, n_expert: int = 384) -> np.ndarray:
    return np.stack([np.bincount(ids[:, i].ravel(), minlength=n_expert) for i in range(ids.shape[1])])  # fmt: skip


def matrix(counts: dict) -> np.ndarray:
    return np.stack([counts[b] for b in sorted(counts)])


def shared(a: dict, b: dict) -> float:
    """Of a's held experts, the share b holds too."""
    return sum(len(set(a[k]) & set(b.get(k, ()))) for k in a) / sum(
        len(v) for v in a.values()
    )


def cmd_score(a) -> None:
    cost = P.read_model(a.model).expert_bytes()
    c = {"matrix": read_counts(a.counts / "matrix.gguf.experts.tsv"), "public": read_counts(a.counts / "public.gguf.experts.tsv")}  # fmt: skip
    c |= {s: read_counts(a.counts / f"matrix.gguf.{s}.experts.tsv") for s in SAVES}
    pick = lambda table: P.choose(table, cost, D.BUDGET, "uneven")  # noqa: E731
    with ProcessPoolExecutor(a.workers) as pool:
        tables = E.load_tables(pool, a.logs)
        by = {s: {n: t[s] for n, t in tables.items()} for s in ("misses", "uses")}
        ranked = [n for n in tables if n not in D.TESTS]
        rng = np.random.default_rng(0)
        fixed = {k: pick(v) for k, v in c.items()}
        fixed["chance"] = pick({b: rng.random(len(v)) for b, v in c["matrix"].items()})
        fixed["both"] = pick({b: c["matrix"][b] + c["public"][b] for b in cost})
        fifteen = {s: D.rank(by[s], ranked, cost) for s in by}
        jobs, keys = [], []
        for n in tables:
            arms = {"alone": {}, **{k: v for k, v in fixed.items() if k in ("public", "chance") or n in D.TESTS}}  # fmt: skip
            if n in D.TESTS:
                arms |= {f"15: {k}": v for k, v in fifteen.items()}
            arms |= {
                f"held out: {s}": D.rank(by[s], E.others_of(tables, n), cost)
                for s in by
            }
            for k, held in arms.items():
                keys.append((n, k))
                jobs.append((a.logs / f"{n}.routing", held))
        got = dict(zip(keys, pool.map(E.score_all, jobs)))
    rows: dict = {}
    for (n, k), g in got.items():
        base = got[n, "alone"]
        rows.setdefault(n, {})[k] = {"saved": 1 - g["loads"] / base["loads"], "tok/s": g["tok/s"], "uses held": g["uses held"]}  # fmt: skip
    clean = [n for n in rows if n in D.TESTS and n not in NEAR]
    near = [n for n in rows if n in NEAR]

    def line(names, arm, f=E.group_mean):
        return f"{100 * f({n: rows[n][arm]['saved'] for n in names}):.1f} % saved, {f({n: rows[n][arm]['tok/s'] for n in names}):.2f} tok/s"  # fmt: skip

    for title, names in ((f"clean tests {clean}", clean), (f"near tests {near}", near), (f"all {len(rows)} texts, by group", list(rows)), ("MiMo's turns", [n for n in rows if D.GROUPS[n] in D.MISSION]), ("the rest", [n for n in rows if D.GROUPS[n] not in D.MISSION])):  # fmt: skip
        print(title)
        for arm in rows[names[0]]:
            if all(arm in rows[n] for n in names):
                print(f"  {arm:18} {line(names, arm)}")
    print("held experts shared with the shipped rule's (15: misses):")
    share = {k: shared(fifteen["misses"], v) for k, v in {**fixed, **fifteen}.items()}
    print("  " + ", ".join(f"{k} {100 * v:.0f} %" for k, v in share.items()))
    print("with the whole matrix's: " + ", ".join(f"{s} {100 * shared(fixed['matrix'], fixed[s]):.1f} %" for s in (*SAVES, "public")))  # fmt: skip
    a.out.write_text(json.dumps({"texts": rows, "shared": share}, indent=1) + "\n")


def cmd_follow(a) -> None:
    cost = P.read_model(a.model).expert_bytes()
    public = read_counts(a.counts / "public.gguf.experts.tsv")
    with ProcessPoolExecutor(a.workers) as pool:
        tables = E.load_tables(pool, a.logs)
        by = {n: t["misses"] for n, t in tables.items()}
        keys, jobs = [], []
        for n in tables:
            others = E.others_of(tables, n)
            groups = len({D.GROUPS[m] for m in others})
            prior = {"held out: misses": E.table_matrix(D.pooled(by, others, cost)) / groups, "public": E.table_matrix(public)}  # fmt: skip
            start = {"held out: misses": D.rank(by, others, cost), "public": P.choose(public, cost, D.BUDGET, "uneven")}  # fmt: skip
            for k in start:
                for arm, spec in {"fixed": None, "follows": {}, "follows, prior 64 tokens": {"weight": 64.0}}.items():  # fmt: skip
                    keys.append((n, k, arm))
                    jobs.append((a.logs / f"{n}.routing", start[k], prior[k], spec))
        got = dict(zip(keys, pool.map(F.replay, jobs)))
    turns = [n for n in tables if D.GROUPS[n] in D.MISSION]
    rest = [n for n in tables if n not in turns]
    for k, arm in dict.fromkeys(key[1:] for key in keys):
        speed = [1000 / E.group_mean({n: got[n, k, arm][i] for n in names}) for names, i in ((tables, 0), (turns, 0), (turns, 1), (rest, 0))]  # fmt: skip
        print(f"{k}, {arm}: " + ", ".join(f"{t} {v:.2f}" for t, v in zip(("all", "turns", "their first 256 tokens", "other text"), speed)) + " tok/s")  # fmt: skip


def alike(x: np.ndarray, y: np.ndarray) -> str:
    """Two [layers, experts] of uses a token."""
    r = [np.corrcoef(p, q)[0, 1] for p, q in zip(x, y)]
    top = [
        len(set(np.argsort(-p)[:69]) & set(np.argsort(-q)[:69])) / 69
        for p, q in zip(x, y)
    ]
    return f"r median {np.median(r):.3f}, lowest {min(r):.3f} (index {int(np.argmin(r))}); uses in common {100 * (np.minimum(x, y).sum() / x.sum()):.1f} %; the 69 most used in common {100 * np.mean(top):.0f} %"  # fmt: skip


def cmd_agree(a) -> None:
    names = [n for n in D.available(a.logs) if n not in D.TESTS]
    each = {n: count(raw_uses(a.logs / f"{n}.routing")[0]) for n in names}
    tokens = {n: v[0].sum() // 8 for n, v in each.items()}
    full = matrix(read_counts(a.counts / "matrix.gguf.experts.tsv"))
    length = {
        n: len((a.logs.parent / f"ids/{n}.ids").read_text().split()) for n in names
    }
    # each text at its whole length's weight, as the calibration has it
    mine = sum(each[n] / tokens[n] * length[n] for n in names) / sum(length.values())
    print(f"the calibration's {tokens_of(a.counts / 'matrix.gguf.experts.tsv')} tokens against the {sum(tokens.values())} read here:", alike(full, mine))  # fmt: skip
    halves = [sum(count(raw_uses(a.logs / f"{n}.routing")[0][h::2]) / (tokens[n] / 2) * length[n] for n in names) / sum(length.values()) for h in (0, 1)]  # fmt: skip
    print("the control, every other token here against the rest:", alike(*halves))
    parts = [sum(count(raw_uses(a.logs / f"{n}.routing")[0][s]) / (tokens[n] // 2) * length[n] for n in names) / sum(length.values()) for s in (slice(None, 2048 // 2), slice(2048 // 2, None))]  # fmt: skip
    parts = [p / p.sum(1, keepdims=True) * 8 for p in parts]
    print("the first 1,024 tokens of each text here against the rest:", alike(*parts))
    rolled = [np.median([np.corrcoef(full[i], mine[j])[0, 1] for i in range(len(full)) if (j := i + d) in range(len(full))]) for d in (-1, 0, 1)]  # fmt: skip
    print("against the layer before, the same, the one after:", np.round(rolled, 3))
    print("public against here:", alike(matrix(read_counts(a.counts / "public.gguf.experts.tsv")), mine))  # fmt: skip


def cmd_exact(a) -> None:
    whole = lambda f: matrix(read_counts(a.counts / f)) * tokens_of(a.counts / f)  # noqa: E731
    theirs = {
        "first6": whole("speed512.gguf.experts.tsv"),
        "last9": whole("matrix.gguf.experts.tsv")
        - whole("matrix.gguf.at_192.experts.tsv"),
    }
    for n, x in theirs.items():
        ids, blocks = raw_uses(a.reader / f"{n}.routing")
        y = count(ids)
        t = len(ids)
        assert x.shape == y.shape and round(x[0].sum() / 8) == t, (n, x[0].sum() / 8, t)
        off = np.abs(x - y).sum(1) / 2 / (8 * t)
        print(f"{n}: {t} tokens, {100 * (1 - off.mean()):.2f} % of the uses the same; a layer: worst {100 * (1 - off.max()):.2f} % (block {blocks[int(off.argmax())]}), first {100 * (1 - off[0]):.2f} %;", alike(x / t, y / t))  # fmt: skip
        nll = np.fromfile(a.reader / f"{n}.nll", np.float32).reshape(-1, 512)
        run = np.cumsum(nll[:, 256:511].mean(1)) / np.arange(1, len(nll) + 1)
        print("  perplexity so far, as llama-imatrix prints it (a chunk's second half):", " ".join(f"{v:.1f}" for v in np.exp(run)))  # fmt: skip
        print(
            "  a chunk's own:",
            " ".join(f"{v:.1f}" for v in np.exp(nll[:, 256:511].mean(1))),
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("what", choices=("score", "follow", "agree", "exact"))
    for k in ("logs", "model", "counts", "reader", "out"):
        ap.add_argument(f"--{k}", type=Path)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    {"score": cmd_score, "follow": cmd_follow, "agree": cmd_agree, "exact": cmd_exact}[
        a.what
    ](a)


if __name__ == "__main__":
    main()
