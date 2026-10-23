#!/usr/bin/env python3
"""One stage-0 check-in (PROCEDURE §22a's procedure, reused by §24c; rock venv, CPU).

For one checkpoint: the 402 FIM recovery items in PSM and SPM order (probe_fim_recovery.py, CPU fp32, as
s0's check-ins were), the sentinel rows' familiarity (BASE_EXPOSURE.md's measure: each of <|fim_prefix|>,
<|fim_middle|>, <|fim_suffix|> as a multiple of the median token row norm, and their pairwise cosines; 0.08x
and ~0 on the base), and the trainer's val losses at that step. One JSON line appended to --out.

  ./.venv/bin/python fim_checkin.py --ckpt RUN/checkpoint-500 --step 500 --train-log LOG --out DIR/checkins.jsonl
"""

from __future__ import annotations

import argparse
import ast
import glob
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ITEMS = os.path.expanduser("~/corpora/rock-olmo-training/v6/stage0/docs/fim_recovery_items.json")
SENTINELS = {"<|fim_prefix|>": 100258, "<|fim_middle|>": 100259, "<|fim_suffix|>": 100260}


def _rows(ckpt: str) -> dict:
    from safetensors.torch import load_file

    out = {}
    for f in sorted(glob.glob(os.path.join(ckpt, "*.safetensors"))):
        sd = load_file(f)
        for k in ("model.embed_tokens.weight", "lm_head.weight"):
            if k in sd:
                out[k] = sd[k].float()
    if "model.embed_tokens.weight" not in out:
        raise SystemExit(f"{ckpt}: no embed_tokens in its safetensors")
    return out


def sentinel_familiarity(ckpt: str, init: str | None = None) -> dict:
    """Norms relative to the median row barely move in a short run: AdamW moves each element by about the
    learning rate per step, so 1,500 steps at 3e-5 random-walk a row by ~0.05 (s0's sentinel rows moved 0.050-
    0.057 against a typical row's 0.021). With `init`, the movement from the init is reported too -- input rows
    and lm_head rows, against the median row's -- which says whether the sentinels get a CONSISTENT direction."""
    W = _rows(ckpt)
    w = W["model.embed_tokens.weight"]
    med = w.norm(dim=1).median().item()
    rows = {n: w[i] for n, i in SENTINELS.items()}
    out = {"median_row_norm": round(med, 3), "rel_norm": {n: round(r.norm().item() / med, 3) for n, r in rows.items()}}
    names = list(rows)
    cos = {}
    for a in range(3):
        for b in range(a + 1, 3):
            x, y = rows[names[a]], rows[names[b]]
            cos[f"{names[a]}~{names[b]}"] = round((x @ y / (x.norm() * y.norm())).item(), 3)
    out["pairwise_cos"] = cos
    if init:
        I = _rows(init)
        for k, tag in (("model.embed_tokens.weight", "embed"), ("lm_head.weight", "lm_head")):
            if k in W and k in I:
                d = (W[k] - I[k]).norm(dim=1)
                out[f"moved_{tag}"] = {"median_row": round(d.median().item(), 4),
                                       **{n: round(d[i].item(), 4) for n, i in SENTINELS.items()}}  # fmt: skip
    return out


def val_at(log: str, step: int, tokens_per_step: int = 32768) -> dict:
    """The eval losses the trainer logged at `step` (its eval lines carry num_input_tokens_seen; a step is
    accum x 4,096 tokens -- 32,768 at accum 8)."""
    out = {}
    if not log or not os.path.exists(log):
        return out
    for line in open(log, errors="replace"):
        line = line.strip()
        if not line.startswith("{'"):
            continue
        try:
            r = ast.literal_eval(line)
        except Exception:
            continue
        for k, v in r.items():
            if k.startswith("eval_") and k.endswith("_loss") and "epoch" in r:
                tok = int(r.get("num_input_tokens_seen", 0))
                if tok and abs(tok / tokens_per_step - step) < 0.5:
                    out[k[5:-5]] = float(v)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--train-log", default="")
    ap.add_argument("--out", required=True, help="checkins.jsonl (probe outputs go beside it)")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--init", default="", help="the run's init weights: report sentinel-row movement from it")
    ap.add_argument("--tokens-per-step", type=int, default=32768, help="accum x seq (§24h runs accum 32)")
    a = ap.parse_args()
    d = os.path.dirname(os.path.abspath(a.out))
    os.makedirs(d, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS=str(a.threads), MKL_NUM_THREADS=str(a.threads), TOKENIZERS_PARALLELISM="false")
    t0 = time.time()
    procs = {}
    for order in ("psm", "spm"):
        o = os.path.join(d, f"step{a.step}_{order}.json")
        procs[order] = subprocess.Popen(
            [sys.executable, os.path.join(HERE, "probe_fim_recovery.py"), "--items", ITEMS, "--models", f"step{a.step}={a.ckpt}",
             "--device", "cpu", "--order", order, "--out", o],
            stdout=open(o.replace(".json", ".log"), "w"), stderr=subprocess.STDOUT, env=env)  # fmt: skip
    for p in procs.values():
        p.wait()
    row = {"step": a.step, "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "ckpt": a.ckpt}
    for order in ("psm", "spm"):
        r = json.load(open(os.path.join(d, f"step{a.step}_{order}.json")))[0]
        row[order] = {c: v["exact"] for c, v in r["by_class"].items()}
        row[f"{order}_all"] = r["exact"]
    row["sentinels"] = sentinel_familiarity(a.ckpt, a.init or None)
    row["val"] = val_at(a.train_log, a.step, a.tokens_per_step)
    row["seconds"] = round(time.time() - t0)
    with open(a.out, "a") as fh:
        fh.write(json.dumps(row) + "\n")
    print(json.dumps(row))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
