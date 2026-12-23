#!/usr/bin/env python3
"""A copy of a one-part GGUF with a fault in it, for a gate that must catch or refuse it (rung 3 with the real member).

    fault_models.py --model M.gguf --out F.gguf --swap LAYER:A:B [--swap ...]   two experts' weights exchanged
    fault_models.py --model M.gguf --out F.gguf --flip TENSOR                   one byte of a tensor's start changed

--swap leaves the model's fingerprint as it was: it reads 64 KiB a tensor, which is expert 0's, so experts from 1 on
can hold anything. That is the fingerprint's stated limit (placement.py: a member's copy is verified in full once, when
it is made), and it lets a real member hold wrong weights without a switch for it in the member. --flip changes the
fingerprint and nothing a run would notice before the handshake.

On macOS the copy is an APFS clone, so it costs only the changed bytes.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import placement as pl


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--swap", action="append", default=[], metavar="LAYER:A:B")
    ap.add_argument("--flip", default="", metavar="TENSOR")
    a = ap.parse_args()
    model = pl.read_model(a.model)
    if sys.platform == "darwin":
        a.out.unlink(missing_ok=True)
        subprocess.run(["cp", "-c", str(a.model), str(a.out)], check=True)
    else:
        shutil.copyfile(a.model, a.out)
    before = pl.fingerprint(model)
    with a.out.open("r+b") as f:
        for spec in a.swap:
            layer, x, y = (int(v) for v in spec.split(":"))
            if min(x, y) < 1:
                ap.error(f"{spec}: expert 0 is in the fingerprint")
            for name, t in model.tensors.items():
                if not name.startswith(f"blk.{layer}.") or "_exps." not in name:
                    continue
                per = t.n_bytes // t.dims[-1]
                raw = []
                for e in (x, y):
                    f.seek(t.offset + e * per)
                    raw.append(f.read(per))
                for e, data in zip((y, x), raw):
                    f.seek(t.offset + e * per)
                    f.write(data)
        if a.flip:
            t = model.tensors[a.flip]
            f.seek(t.offset)
            byte = f.read(1)[0]
            f.seek(t.offset)
            f.write(bytes([byte ^ 1]))
    after = pl.fingerprint(pl.read_model(a.out))
    if (after == before) == bool(a.flip):
        raise SystemExit(f"{a.out}: fingerprint {after}, the model's is {before}")
    print(after)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
