#!/usr/bin/env python3
"""The request trace for the member's tests (rig + Mac split, rung 1c, 2026-12-22): the EVAL requests the rig would
send, one a layer of every token of a routing log, for a placement. Rungs 2a / 2b replay it against a member at token
cadence (PLAN.md section 10).

    python dev/moe_stream/split/trace.py --placement <placement.json> --log <routing log> --model <the GGUF> \\
        --norm-weights yes|no [--weights-scale S] --out <trace.bin>

Each record is the plan's EVAL (PLAN.md section 6) for one (token, layer), under EXACT routing: the logged experts,
of which the ones the placement gives the member are asked (the rest are -1, the rig's own), with the router's
weights and the layer's expert input as logged. The weights are recomputed on the CPU from the logged input and the
GGUF's router (the gating the GGUF names; then, with ``--norm-weights yes``, divided by the k chosen ones' sum,
clamped at 6.1e-5 as llama.cpp does; then times ``--weights-scale`` unless it is 0 or 1). A model's builder decides
the normalisation, not its GGUF (MiMo: ``build_moe_ffn(..., norm_w = true, hparams.expert_weights_scale)`` with no
scale key, so ``--norm-weights yes``), hence the flag. The rig's own weights can differ from these in the last bits.

trace.bin, little-endian::

    header, 128 bytes:
      char[8]  magic "SPLTRC01"
      u32      version (1)
      u32      n_embd
      u32      k (the experts a token uses)
      u32      n_tok a record (1)
      u64      records
      u8[32]   the placement's hash (its sha256 digest)
      u8[32]   the model's fingerprint (its sha256 digest)
      zeros to 128
    records, 16 + 8 k + 4 n_embd bytes each, in the order the rig would send them:
      u32      seq      the record's index, from 0
      i32      layer    the block
      i32      token    the token's index in the log (for the replayer's cadence; not part of EVAL)
      i32      n_tok    1
      i32[k]   ids      the expert asked of the member, or -1 where the pair is the rig's
      f32[k]   weights  the pair's router weight, or 0 where the pair is the rig's
      f32[n_embd] x     the layer's expert input (the FFN-normed hidden state)

A record whose ids are all -1 asks nothing; it is kept so the trace covers every (token, layer) of the log, and the
sidecar (``<out>.json``) counts them. The expected RESULT is not in the trace: rung 2b computes it from the member's
own llama.cpp run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import placement as P  # noqa: E402

MAGIC = b"SPLTRC01"
VERSION = 1
HEADER = 128


def record_dtype(k: int, n_embd: int) -> np.dtype:
    return np.dtype(
        [
            ("seq", "<u4"),
            ("layer", "<i4"),
            ("token", "<i4"),
            ("n_tok", "<i4"),
            ("ids", "<i4", (k,)),
            ("weights", "<f4", (k,)),
            ("x", "<f4", (n_embd,)),
        ]
    )


def header(
    n_embd: int, k: int, n_records: int, placement_hash: str, fingerprint: str
) -> bytes:
    h = (
        MAGIC
        + np.array([VERSION, n_embd, k, 1], "<u4").tobytes()
        + np.array([n_records], "<u8").tobytes()
    )
    h += bytes.fromhex(placement_hash.split(":", 1)[1]) + bytes.fromhex(
        fingerprint.split(":", 1)[1]
    )
    return h + bytes(HEADER - len(h))


def read_header(path: Path) -> dict:
    with Path(path).open("rb") as f:
        h = f.read(HEADER)
    if h[:8] != MAGIC:
        raise ValueError(f"{path}: not a split request trace")
    version, n_embd, k, n_tok = np.frombuffer(h[8:24], "<u4").tolist()
    (n,) = np.frombuffer(h[24:32], "<u8").tolist()
    return {
        "version": version,
        "n_embd": n_embd,
        "k": k,
        "n_tok": n_tok,
        "records": n,
        "placement_hash": "sha256:" + h[32:64].hex(),
        "fingerprint": "sha256:" + h[64:96].hex(),
    }


def weights(
    router: P.Router, logits: np.ndarray, ids: np.ndarray, norm: bool, scale: float
) -> np.ndarray:
    """The router's weights of the chosen ``ids`` [n, k] from ``logits`` [n, n_expert]."""
    p = np.take_along_axis(
        router.probs(logits.astype(np.float64)), ids.astype(np.int64), axis=1
    )
    if norm:
        p = p / np.maximum(p.sum(1, keepdims=True), 6.103515625e-5)
    if scale not in (0.0, 1.0):
        p = p * scale
    return p.astype(np.float32)


def main(argv: list | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--placement", type=Path, required=True)
    ap.add_argument("--log", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument(
        "--norm-weights",
        choices=("yes", "no"),
        required=True,
        help="as the model's builder: norm_w",
    )
    ap.add_argument(
        "--weights-scale",
        type=float,
        default=0.0,
        help="as the builder's w_scale (0 or 1: none)",
    )
    ap.add_argument("--member", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    placement = json.loads(a.placement.read_text())
    model = P.read_model(a.model)
    errs = P.verify(placement, model)
    if errs:
        raise SystemExit("placement refused: " + "; ".join(errs))
    log = P.read_log(a.log)
    router = P.read_router(model, log.layers)
    held = {
        int(b): np.array(v, dtype=np.int64)
        for b, v in placement["members"][a.member]["layers"].items()
    }
    k, n_embd = log.n_used, log.n_embd
    dt = record_dtype(k, n_embd)
    n = len(log.layer)
    asked_pairs = np.zeros(n, dtype=np.int64)
    tmp = a.out.with_name(a.out.name + ".tmp")
    digest = hashlib.sha256()
    with tmp.open("wb") as f:
        head = header(
            n_embd, k, n, placement["hash"], placement["model"]["fingerprint"]
        )
        f.write(head)
        digest.update(head)
        for lo in range(0, n, 2048):
            rows = np.arange(lo, min(n, lo + 2048))
            x = log.x(rows)
            ids = log.ids[rows]
            lay = log.layer[rows]
            logits = np.empty((len(rows), log.n_expert), dtype=np.float64)
            for b in np.unique(lay):
                sel = lay == b
                logits[sel] = (
                    x[sel].astype(np.float64) @ router.gate[int(b)].astype(np.float64).T
                )
            w = weights(router, logits, ids, a.norm_weights == "yes", a.weights_scale)
            mine = np.zeros(ids.shape, dtype=bool)
            for b in np.unique(lay):
                sel = lay == b
                mine[sel] = np.isin(ids[sel], held.get(int(b), np.empty(0, np.int64)))
            rec = np.zeros(len(rows), dtype=dt)
            rec["seq"] = rows
            rec["layer"] = lay
            rec["token"] = log.token[rows]
            rec["n_tok"] = 1
            rec["ids"] = np.where(mine, ids, -1)
            rec["weights"] = np.where(mine, w, 0.0)
            rec["x"] = x
            asked_pairs[rows] = mine.sum(1)
            buf = rec.tobytes()
            f.write(buf)
            digest.update(buf)
    os.replace(tmp, a.out)
    tokens_short = int((np.bincount(log.token) < len(log.layers)).sum())
    side = {
        "format": f"split request trace v{VERSION} (dev/moe_stream/split/trace.py docstring)",
        "trace": str(a.out),
        "sha256": digest.hexdigest(),
        "bytes": a.out.stat().st_size,
        "record_bytes": dt.itemsize,
        "records": n,
        "tokens": log.n_tokens,
        "layers": len(log.layers),
        "tokens_without_every_layer": tokens_short,
        "records_asking_nothing": int((asked_pairs == 0).sum()),
        "pairs_asked": int(asked_pairs.sum()),
        "pairs_asked_a_record": float(asked_pairs.mean()),
        "pairs_asked_a_record_p90": float(np.percentile(asked_pairs, 90)),
        "placement": str(a.placement),
        "placement_hash": placement["hash"],
        "model_fingerprint": placement["model"]["fingerprint"],
        "log": str(a.log),
        "routing": "exact (the logged experts)",
        "weights": f"{router.gating}, norm {a.norm_weights}, scale {a.weights_scale}: recomputed on the CPU",
    }
    a.out.with_name(a.out.name + ".json").write_text(json.dumps(side, indent=1) + "\n")
    print(json.dumps(side, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
