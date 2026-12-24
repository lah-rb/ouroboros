#!/usr/bin/env python3
"""An importance matrix before it is used (reference.yaml S12). No card.

    matrix.py clean   IN.gguf OUT.gguf      without the tensors whose every input was exactly zero
    matrix.py compare A.gguf B.gguf         the always-on statistics of two passes over the SAME tokens

``clean``: weights of zero would let the quantiser write anything into such a tensor, so it is quantised as without a matrix. MiMo-V2.6-Pro's attention
is silent in 12 of its 70 layers and exactly zero in four on every text.
``compare``: whether a pass computed what it should. The pass's own perplexity does not say (a calibration text with prompts in it reads in the thousands on a sound pass); the same
tokens by a second path do, for instance another micro-batch, or the CPU. MiMo's two paths on the cards agreed with the CPU to 0.5 % in the median.
"""

from __future__ import annotations

import sys

import numpy as np

SUMS, COUNTS = ".in_sum2", ".counts"
#: a tensor whose input has a smaller mean square is silent: MiMo's live ones read 0.02 to 2
SILENT = 2e-5


def clean(source: str, dest: str) -> None:
    from gguf import GGUFReader, GGUFValueType, GGUFWriter

    r, w = GGUFReader(source), GGUFWriter(dest, "imatrix")
    silent = {t.name.removesuffix(SUMS) for t in r.tensors if t.name.endswith(SUMS) and not np.any(t.data)}  # fmt: skip
    for key, field in r.fields.items():
        if key.startswith("GGUF.") or key == "general.architecture":
            continue  # the writer's own
        if field.types[0] == GGUFValueType.ARRAY:
            w.add_array(key, field.contents())
        else:
            w.add_key_value(key, field.contents(), field.types[0])
    for t in r.tensors:
        if t.name.rpartition(".")[0] in silent:
            continue
        if not t.name.endswith(".stats") and not np.isfinite(t.data).all():
            sys.exit(f"{source}: {t.name} is not finite")
        w.add_tensor(t.name, np.array(t.data))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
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


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] not in ("clean", "compare"):
        sys.exit(__doc__)
    {"clean": clean, "compare": compare}[sys.argv[1]](*sys.argv[2:])
