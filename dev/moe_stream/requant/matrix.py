#!/usr/bin/env python3
"""An importance matrix before it is used (reference.yaml S12). No card.

    matrix.py clean   IN.gguf OUT.gguf      without the tensors whose every input was exactly zero
    matrix.py compare A.gguf B.gguf         the always-on statistics of two passes over the SAME tokens
    matrix.py trend   DIR                   whether more text still moves it, from the copies a pass saved (bench.py --save-every)
    matrix.py halves  DIR A.gguf B.gguf     two matrices of that pass that share no text, for the quantiser
    matrix.py regret  --source S.gguf --none N.gguf --a QA.gguf --b QB.gguf --ma A.gguf --mb B.gguf [--layers 1,8,...]
                                            what the noise left in the matrix costs in what the quantiser writes: SETTLED, or EXTEND THE PASS

``clean``: weights of zero would let the quantiser write anything into such a tensor, so it is quantised as without a matrix. MiMo-V2.6-Pro's attention
is silent in 12 of its 70 layers and exactly zero in four on every text.
``compare``: whether a pass computed what it should. The pass's own perplexity does not say (a calibration text with prompts in it reads in the thousands on a sound pass); the same
tokens by a second path do, for instance another micro-batch, or the CPU. MiMo's two paths on the cards agreed with the CPU to 0.5 % in the median.

IS THE MATRIX SETTLED (the operator, 2026-12-28: "if it is still changing at the end of the run, we should consider extending the run"). DIR holds the pass's copies
matrix.part.gguf.at_N and, once it has ended, matrix.gguf. They are running sums, so the difference of two is the statistics of the text between them, and any set
of chunks is a matrix of its own. A copy holds what its counts say, tensor by tensor: llama-imatrix saves the copy named at_N as the Nth chunk's first tensor is
collected, so that one holds N chunks and every other N - 1. All by ``compare``'s measure for a tensor: the sum over its input columns of |a - b|, over the sum
of b, each column's mean square.
``trend`` reads three things. STEPS: each copy against the next, which falls as the text grows whether or not the matrix is any good. THE TEXT ADDED at a step as
a matrix of its own, against the copy before: flat means the new text differs from the old as any text of its kind does (noise); rising means another kind of text.
HALVES: alternate groups of chunks, two matrices with no text in common: what a matrix made on other text of this kind would look like. The whole matrix's own
error is about half of it. For scale: Kimi K3.1 Pro at 24,576 tokens read 4.2 % in the median between halves, MiMo's two paths over the SAME tokens 0.5 %.
``regret`` decides, since a matrix matters only through what the quantiser writes with it. ``halves`` writes the two out; quantise the same type file with each
(QA, QB) and with none (QN) from the source S (make_trunk.py's WORK/dense.gguf). For a tensor W and a matrix's importance imp, the error the quantiser works
against is E_imp(Q) = sum over columns j of imp_j * sum over rows i of (Q_ij - W_ij)^2. Then, judged by B's importance (and the same with the halves exchanged):
  GAIN     E_B(QN) / E_B(QB) - 1    what a matrix buys at all
  REGRET   E_B(QA) / E_B(QB) - 1    what it costs to have used the OTHER half's matrix
  SAME     the share of weights QA and QB wrote identically
Each half holds half the text, so the whole matrix is better than either and REGRET overstates its noise. THE RULE, written down before the first result on Kimi
(2026-12-28): EXTEND THE PASS if REGRET's median is over 2 % or its 90th percentile over a fifth of GAIN's median; it then ends in failure. Kimi at 12,288 tokens
a half, 190 tensors of 16 layers: GAIN 14.9 % in the median, REGRET 0.033 % and 0.46 % at the 90th percentile (the limit 3.0 %).
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np

SUMS, COUNTS = ".in_sum2", ".counts"
#: what a pass adds up; its `.stats` are made from them at the end
ADDED = (SUMS, ".in_sum", COUNTS)
#: a tensor whose input has a smaller mean square is silent: MiMo's live ones read 0.02 to 2
SILENT = 2e-5
#: the rule of ``regret``
REGRET_MEDIAN, REGRET_OF_GAIN = 0.02, 0.2


def _carry(r, w) -> None:
    """A matrix's own keys, into a new one."""
    from gguf import GGUFValueType

    for key, field in r.fields.items():
        if key.startswith("GGUF.") or key == "general.architecture":
            continue  # the writer's own
        if field.types[0] == GGUFValueType.ARRAY:
            w.add_array(key, field.contents())
        else:
            w.add_key_value(key, field.contents(), field.types[0])


def _close(w) -> None:
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def clean(source: str, dest: str) -> None:
    from gguf import GGUFReader, GGUFWriter

    r, w = GGUFReader(source), GGUFWriter(dest, "imatrix")
    silent = {t.name.removesuffix(SUMS) for t in r.tensors if t.name.endswith(SUMS) and not np.any(t.data)}  # fmt: skip
    _carry(r, w)
    for t in r.tensors:
        if t.name.rpartition(".")[0] in silent:
            continue
        if not t.name.endswith(".stats") and not np.isfinite(t.data).all():
            sys.exit(f"{source}: {t.name} is not finite")
        w.add_tensor(t.name, np.array(t.data))
    _close(w)
    print(f"{dest}: left out {sorted(silent) or 'nothing'}")


def always_on(path: str) -> dict:
    """{tensor: the mean square of each input column}; the experts' are not the always-on part's."""
    from gguf import GGUFReader

    t = {x.name: np.array(x.data).ravel() for x in GGUFReader(path).tensors}
    return {
        n.removesuffix(SUMS): v / t[n.removesuffix(SUMS) + COUNTS][0]
        for n, v in t.items()
        if n.endswith(SUMS) and "_exps" not in n
    }


def compare(one: str, two: str) -> None:
    a, b = always_on(one), always_on(two)
    if set(a) != set(b):
        sys.exit(f"not the same tensors: {sorted(set(a) ^ set(b))[:4]}")
    live = [n for n in a if b[n].mean() > SILENT]
    off = {n: np.abs(a[n] - b[n]).sum() / b[n].sum() for n in live}
    v = np.array(list(off.values()))
    worst = max(off, key=off.get)
    print(f"{len(live)} live tensors of {len(a)}: difference {100 * np.median(v):.1f} % in the median, {100 * np.quantile(v, 0.9):.1f} % at the 90th percentile, {100 * v.max():.1f} % at worst ({worst})")  # fmt: skip


# ── the copies of a pass ────────────────────────────────────────────────────


class Text(NamedTuple):
    """The always-on statistics of some of a pass's text: a copy, or what lies between two."""

    tokens: int
    sums: dict  # {tensor: the sum of each input column's squares}
    counts: dict  # {tensor: the tokens it saw}
    path: Path | None = None

    def matrix(self) -> dict:
        return {n: v / self.counts[n] for n, v in self.sums.items() if self.counts[n] > 0}  # fmt: skip


class Reading(NamedTuple):
    tokens: int
    against: int
    off: dict  # {tensor: its difference}; the silent ones are not in it


def _text(path: Path) -> Text:
    from gguf import GGUFReader

    t = {x.name: np.array(x.data, dtype=np.float64).ravel() for x in GGUFReader(str(path)).tensors}  # fmt: skip
    names = [n.removesuffix(SUMS) for n in t if n.endswith(SUMS) and "_exps" not in n]
    counts = {n: float(t[n + COUNTS][0]) for n in names}
    # most tensors' count: the one a pass collects first is a chunk ahead in a copy (llama-imatrix saves as it is collected)
    tokens = int(np.median(list(counts.values())))
    return Text(tokens, {n: t[n + SUMS] for n in names}, counts, path)


def _paths(d: Path) -> list:
    found = [p for p in d.glob("matrix.part.gguf.at_*") if re.search(r"at_\d+$", p.name)]  # fmt: skip
    return found + [p for p in (d / "matrix.gguf",) if p.exists()]


def copies(d: Path) -> list:
    """The pass's copies by the tokens they hold, the matrix itself last where the pass has ended."""
    read = sorted((_text(p) for p in _paths(d)), key=lambda c: (c.tokens, c.path.name != "matrix.gguf"))  # fmt: skip
    kept = [c for k, c in enumerate(read) if k == 0 or c.tokens > read[k - 1].tokens]
    if len(kept) < 2:
        sys.exit(f"{d}: {len(kept)} of a pass's copies (matrix.part.gguf.at_N, matrix.gguf), and two copies or more are read: bench.py --save-every N saves them")  # fmt: skip
    return kept


def groups(read: list) -> list:
    """What each copy added to the one before; the first is itself."""
    out = [read[0]]
    for before, now in zip(read, read[1:]):
        sums = {n: now.sums[n] - before.sums[n] for n in now.sums if n in before.sums}
        counts = {n: now.counts[n] - before.counts[n] for n in sums}
        out.append(Text(now.tokens - before.tokens, sums, counts))
    return out


def _together(parts: list) -> Text:
    names = set.intersection(*(set(p.sums) for p in parts))
    return Text(
        sum(p.tokens for p in parts),
        {n: sum(p.sums[n] for p in parts) for n in names},
        {n: sum(p.counts[n] for p in parts) for n in names},
    )


def _off(one: Text, two: Text) -> Reading:
    a, b = one.matrix(), two.matrix()
    live = [n for n in a if n in b and a[n].mean() > SILENT and b[n].mean() > SILENT]
    return Reading(one.tokens, two.tokens, {n: float(np.abs(a[n] - b[n]).sum() / b[n].sum()) for n in live})  # fmt: skip


def trend(d: Path) -> tuple:
    """(the steps, the text added at each, the halves)."""
    read = copies(d)
    parts = groups(read)
    steps = [_off(a, b) for a, b in zip(read, read[1:])]
    added = [_off(part, before) for before, part in zip(read, parts[1:])]
    return steps, added, _off(_together(parts[0::2]), _together(parts[1::2]))


def role(name: str) -> str:
    return re.sub(r"^blk\.\d+\.", "", name).removesuffix(".weight")


def _say(off: dict, worst: bool = True) -> str:
    v = np.array(list(off.values()))
    said = f"median {100 * np.median(v):.1f} %, 90th percentile {100 * np.quantile(v, 0.9):.1f} %"  # fmt: skip
    return said + (f", worst {100 * v.max():.1f} % ({max(off, key=off.get)})" if worst else "")  # fmt: skip


def show_trend(d: Path) -> None:
    steps, added, halves = trend(d)
    held = [steps[0].tokens, *(s.against for s in steps)]
    print("copies after " + ", ".join(f"{n:,}" for n in held) + " tokens")
    print("STEPS, each copy against the next:")
    for s in steps:
        print(f"  {s.tokens:>9,} -> {s.against:,}: {_say(s.off)}")
    print("THE TEXT ADDED at a step, as a matrix of its own, against the copy before:")
    for s in added:
        print(f"  {s.tokens:>9,} on {s.against:,}: {_say(s.off)}")
    print(f"HALVES ({halves.tokens:,} tokens against {halves.against:,}, no text shared), {len(halves.off)} live tensors:")  # fmt: skip
    print(f"  {_say(halves.off)}")
    roles: dict = {}
    for n, v in halves.off.items():
        roles.setdefault(role(n), {})[n] = v
    for r, off in sorted(roles.items(), key=lambda x: -np.median(list(x[1].values()))):
        print(f"  {r} ({len(off)}): {_say(off, worst=False)}")


def halves(d: Path, one: str, two: str) -> None:
    """``trend``'s halves as matrices: every tensor's sums, the experts' too. A tensor silent in a half is left out of it,
    as ``clean`` does. The keys and the `.stats` are the last copy's: the quantiser reads sums and counts.
    """
    from gguf import GGUFReader, GGUFWriter

    paths = [c.path for c in copies(d)]
    last = GGUFReader(str(paths[-1]))
    read = [{t.name: np.array(t.data, dtype=np.float64) for t in GGUFReader(str(p)).tensors if t.name.endswith(ADDED)} for p in paths]  # fmt: skip
    parts = [read[0]] + [{n: now[n] - before[n] for n in now} for before, now in zip(read, read[1:])]  # fmt: skip
    for out, mine in ((one, parts[0::2]), (two, parts[1::2])):
        total = {n: sum(p[n] for p in mine) for n in mine[0]}
        silent = {n.removesuffix(SUMS) for n, v in total.items() if n.endswith(SUMS) and not np.any(v)}  # fmt: skip
        w = GGUFWriter(out, "imatrix")
        _carry(last, w)
        for t in last.tensors:
            if t.name.rpartition(".")[0] in silent:
                continue
            v = total.get(t.name, t.data)
            w.add_tensor(t.name, np.asarray(v, dtype=np.array(t.data).dtype))
        _close(w)
        tokens = np.median([np.ravel(v)[0] for n, v in total.items() if n.endswith(COUNTS) and "_exps" not in n])  # fmt: skip
        print(f"{out}: {len(mine)} of {len(parts)} groups, {int(tokens):,} tokens, left out {sorted(silent) or 'nothing'}")  # fmt: skip


# ── what the noise costs ────────────────────────────────────────────────────


class Regret(NamedTuple):
    name: str
    gain: tuple  # judged by B's importance, by A's
    regret: tuple
    same: float
    plain: float  # the unweighted error with a matrix against without


def regret(a: argparse.Namespace) -> list:
    from gguf import GGUFReader
    from gguf.quants import dequantize

    files = {k: {t.name: t for t in GGUFReader(getattr(a, k)).tensors} for k in ("source", "none", "a", "b")}  # fmt: skip
    importance = {k: always_on(getattr(a, k)) for k in ("ma", "mb")}
    layers = {int(x) for x in a.layers.split(",")} if a.layers else None
    names = [
        n
        for n, t in files["a"].items()
        if (m := re.match(r"blk\.(\d+)\.", n))
        and (layers is None or int(m[1]) in layers)
        and all(n in importance[k] for k in importance)
        and all(n in files[k] for k in files)
        and t.tensor_type != files["source"][n].tensor_type
        and len(t.shape) == 2
        and int(t.shape[0]) == importance["ma"][n].size
    ]
    if not names:
        sys.exit(f"no requantised tensor of layers {a.layers or 'any'} with statistics in both matrices")  # fmt: skip
    rows = []
    for n in names:
        w = {k: dequantize(f[n].data, f[n].tensor_type).astype(np.float64) for k, f in files.items()}  # fmt: skip
        e = {
            k: ((w[k] - w["source"]) ** 2).sum(axis=0) for k in ("none", "a", "b")
        }  # a column's squared error
        ia, ib = (importance[k][n].astype(np.float64) for k in ("ma", "mb"))
        own = {"a": float((ia * e["a"]).sum()), "b": float((ib * e["b"]).sum())}
        if not all(own.values()):
            sys.exit(f"{n}: written without error, so it was not requantised from --source")  # fmt: skip
        rows.append(
            Regret(
                n,
                (float((ib * e["none"]).sum()) / own["b"] - 1, float((ia * e["none"]).sum()) / own["a"] - 1),
                (float((ib * e["a"]).sum()) / own["b"] - 1, float((ia * e["b"]).sum()) / own["a"] - 1),
                float((w["a"] == w["b"]).mean()),
                float(e["a"].sum() / e["none"].sum() - 1),
            )
        )  # fmt: skip
    return rows


def show_regret(a: argparse.Namespace) -> None:
    rows = regret(a)

    def q(x, p):
        return 100 * np.quantile(np.ravel(x), p)

    gain, cost = np.array([r.gain for r in rows]), np.array([r.regret for r in rows])
    same, plain = [r.same for r in rows], [r.plain for r in rows]
    layers = {re.match(r"blk\.(\d+)", r.name)[1] for r in rows}
    print(f"{len(rows)} requantised tensors of {len(layers)} layers")
    print(f"GAIN    median {q(gain, 0.5):.1f} %, 10th percentile {q(gain, 0.1):.1f} %, 90th {q(gain, 0.9):.1f} %")  # fmt: skip
    print(f"REGRET  median {q(cost, 0.5):.2f} %, 90th percentile {q(cost, 0.9):.2f} %, worst {100 * cost.max():.1f} %")  # fmt: skip
    print(f"SAME    median {q(same, 0.5):.1f} % of the weights written identically, least {100 * min(same):.1f} %")  # fmt: skip
    print(f"(the unweighted error with a matrix against without: median {q(plain, 0.5):+.1f} %)")  # fmt: skip
    roles: dict = {}
    for k, r in enumerate(rows):
        roles.setdefault(role(r.name), []).append(k)
    for name, at in sorted(roles.items(), key=lambda x: -np.median(gain[x[1]])):
        print(f"  {name} ({len(at)}): GAIN median {q(gain[at], 0.5):.1f} %; REGRET median {q(cost[at], 0.5):.2f} %, 90th {q(cost[at], 0.9):.2f} %, worst {100 * cost[at].max():.1f} %")  # fmt: skip
    worst = max(rows, key=lambda r: max(r.regret))
    print(f"the worst tensor: {worst.name}, regret {100 * max(worst.regret):.1f} %, gain {100 * worst.gain[0]:.1f} %")  # fmt: skip
    limit = REGRET_OF_GAIN * q(gain, 0.5)
    over = q(cost, 0.5) > 100 * REGRET_MEDIAN or q(cost, 0.9) > limit
    rule = f"REGRET's median at most {100 * REGRET_MEDIAN:.0f} % and its 90th percentile at most a fifth of GAIN's median ({limit:.2f} %)"  # fmt: skip
    if over:
        print(f"EXTEND THE PASS: the rule is {rule}")
        sys.exit(1)
    print(f"SETTLED: {rule}")


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    sub = ap.add_subparsers(dest="what", required=True)
    for name, args in (("clean", ("source", "dest")), ("compare", ("one", "two")), ("trend", ("dir",)), ("halves", ("dir", "one", "two"))):  # fmt: skip
        p = sub.add_parser(name)
        for arg in args:
            p.add_argument(arg, type=Path if arg == "dir" else str)
    p = sub.add_parser("regret")
    for name, what in (
        ("source", "the always-on tensors as they were (make_trunk.py's WORK/dense.gguf)"),
        ("none", "quantised without a matrix"),
        ("a", "quantised with --ma"),
        ("b", "quantised with --mb"),
        ("ma", "a half's matrix (halves)"),
        ("mb", "the other half's"),
    ):  # fmt: skip
        p.add_argument(f"--{name}", required=True, help=what)
    p.add_argument("--layers", help="a sample of the layers, by number; every layer without it")  # fmt: skip
    return ap


def main(argv: list | None = None) -> None:
    a = parser().parse_args(argv)
    if a.what == "clean":
        clean(a.source, a.dest)
    elif a.what == "compare":
        compare(a.one, a.two)
    elif a.what == "trend":
        show_trend(a.dir)
    elif a.what == "halves":
        halves(a.dir, a.one, a.two)
    else:
        show_regret(a)


if __name__ == "__main__":
    main()
