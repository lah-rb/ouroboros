#!/usr/bin/env python3
"""Re-order the UNREAD part of a run's replay pool so FIM blocks keep their rate per step (rock venv).

WHY (p23, operator 2026-10-18). The share dropped from 0.50 to 0.40: 8 replay blocks a step became 6. Drawn
from the same walk, the FIM rows (a third of the replay documents, rearranged with the sentinels) would fall
by a quarter. The operator: "try to maintain FIM roughly where it is now -- a greater share of the replay as
FIM". So from the resume step on, the walk's unread blocks are re-ordered, each class kept in its own walk
order, so FIM tokens per step match the last WINDOW steps'. Nothing already read is read again: the override
starts at the replay cursor of the resume step, and it holds exactly the blocks the plain walk had not
reached.

    ./.venv/bin/python pool_order.py --run-dir RUN --corpus CORPUS/stage1 --replay-jsonl CORPUS/../replay_combined.jsonl \\
        --from-step N --share 0.40 [--dry-run]

The run dir's schedule must already carry the new share from step N (it does not change the cursor at N).
train_full.py reads the override on --resume (replay_control.load_pool_order).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import time

import numpy as np

import replay_control as RC


def fim_doc_ids(replay_jsonl: str) -> set[str]:
    """doc_ids of the rearranged rows (fim_transform relabels them fim/<subset>; the doc_id is the source's)."""
    ids = set()
    with open(replay_jsonl) as fh:
        for line in fh:
            if '"source": "fim/' in line[:400] or '"source":"fim/' in line[:400]:
                ids.add(json.loads(line)["doc_id"])
    return ids


def block_fim_fraction(corpus: str, fim_ids: set[str], seq: int) -> np.ndarray:
    """Each pool block's FIM token share, in PackedDataset order (shards sorted by name)."""
    out = []
    for p in sorted(glob.glob(os.path.join(corpus, "pool-replay-*.idx.json"))):
        for spans in json.load(open(p)):
            out.append(sum(e - s for d, s, e in spans if d in fim_ids) / seq)
    return np.asarray(out, dtype=float)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--corpus", required=True, help="the packed stage dir (pool-replay-*)")
    ap.add_argument("--replay-jsonl", required=True, help="the replay file the pool was packed from")
    ap.add_argument("--from-step", type=int, required=True, help="the resume step")
    ap.add_argument("--share", type=float, required=True, help="the share from that step")
    ap.add_argument("--accum", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20260824)
    ap.add_argument("--window", type=int, default=500, help="steps whose FIM rate is kept")
    ap.add_argument("--max-share", type=float, default=0.50)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    seq = int(json.load(open(os.path.join(a.corpus, "manifest.json")))["seq"])
    sched = RC.ReplaySchedule(os.path.join(a.run_dir, RC.SCHEDULE_FILE), 0.0)
    if abs(sched.share_at(a.from_step) - a.share) > 1e-9:
        raise SystemExit(f"the schedule reads {sched.share_at(a.from_step)} at step {a.from_step}, not {a.share}: "
                         f"set it first (ReplaySchedule.set_from)")  # fmt: skip
    if os.path.exists(os.path.join(a.run_dir, RC.POOL_ORDER_META)):
        raise SystemExit("an override already exists; move it aside to rebuild")
    fim = fim_doc_ids(a.replay_jsonl)
    frac = block_fim_fraction(a.corpus, fim, seq)
    n_pool = len(frac)
    perm = RC.pool_permutation(a.seed, n_pool)
    cursor = RC.replay_before_step(sched, a.accum, a.from_step)
    lo = RC.replay_before_step(sched, a.accum, max(0, a.from_step - a.window))
    recent = frac[perm[lo:cursor]]
    fim_per_step = float(recent.sum()) / max(1, a.from_step - max(0, a.from_step - a.window))
    slots = RC.replay_slots(a.accum, a.share)
    target = fim_per_step / slots
    remaining = perm[cursor:]
    order = RC.enrich_order(remaining, frac[remaining], target)

    # the supply: how far into the walk the target holds, against what the rest of the run will draw
    got = np.cumsum(frac[order])
    hold = int(np.argmax(got < target * np.arange(1, len(order) + 1) - 1.0)) or len(order)
    print(f"pool {n_pool:,} blocks, FIM token share {frac.mean():.3f}; cursor at step {a.from_step}: {cursor:,} read")
    print(f"last {a.window} steps: {fim_per_step:.3f} FIM blocks/step ({recent.mean():.3f} of {len(recent):,} replay blocks)")
    print(f"share {a.share}: {slots} replay slots/step -> FIM share of replay {target:.3f} "
          f"(plain walk would give {frac[remaining].mean():.3f})")  # fmt: skip
    print(f"the target holds for the first {hold:,} of {len(order):,} unread blocks "
          f"(= {hold // slots:,} steps at {a.share}, {hold // RC.replay_slots(a.accum, a.max_share):,} at {a.max_share})")  # fmt: skip
    first = frac[order[: slots * 1000]].mean()
    print(f"check: the first 1,000 steps' FIM share of replay {first:.3f} (target {target:.3f})")
    assert sorted(order.tolist()) == sorted(remaining.tolist()), "not a permutation of the unread blocks"
    if a.dry_run:
        return 0
    np.save(os.path.join(a.run_dir, RC.POOL_ORDER_FILE), order)
    meta = {"from_step": a.from_step, "from_cursor": cursor, "n_pool": n_pool, "share": a.share,
            "fim_per_step_before": fim_per_step, "fim_share_target": target, "holds_blocks": hold,
            "seed": a.seed, "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "note": f"FIM held at {fim_per_step:.2f} blocks/step: {target:.0%} of replay at share {a.share}"}  # fmt: skip
    json.dump(meta, open(os.path.join(a.run_dir, RC.POOL_ORDER_META), "w"), indent=1)
    print(f"wrote {RC.POOL_ORDER_FILE} + {RC.POOL_ORDER_META} in {a.run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
