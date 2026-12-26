#!/usr/bin/env python3
"""The arithmetic behind REHEARSAL.md: MiMo's logged routing replayed through the rehearsal's tiers. CPU only, no model is loaded.

    replay.py place  --logs DIR --model GGUF --out P.json          the member's smaller placement, ranked at the rig's slots together
    replay.py tiers  --logs DIR --model GGUF --placement P.json --today T.json [--out tiers.json]
    replay.py follow --logs DIR --model GGUF --placement P.json    the member's set following the text against the set fixed, exact routing
    replay.py sweep  --logs DIR --placement P.json                 distinct experts a layer in a micro-batch

What is replayed is split/placement.py's ``simulate`` (the loader's own slot rule, held to the rig's counters on 2026-12-22): the card
and host slots are ONE store of CARD + HOST slots here, because which of the two holds an expert changes who computes it and not
whether the drive is read. The lean is open loop: the logged inputs are the exact run's.

THE CLOCK (``layer_ms``), from the measured facts in PLAN.md. A layer's three tiers work side by side, so a layer costs the slowest:
    the member       0.76 + 0.31 + 0.054 n ms (rung 2b, at a pace of a few ms between layers)
    the host's CPU   0.08 + 0.30 n ms for the experts it holds: its memory's bandwidth (MiMo from its host slots, resident only: 469 experts, 9.4 GB, in 136 ms)
    the drive        FIRST + EACH x misses ms: read, decoded on a card, copied back
and a token adds REST ms for what is not experts. FIRST and EACH are read off PACK's bench of 2026-12-26 (moe-pack-bench on MiMo's pack, chunks of 512 KiB) and REST off
the merged tree's run on MiMo without a member the same day (mimo_tiers.sh, 14:38): 505 ms a token of which 485 in the layers' experts. ``tiers`` prints the shape
without the member too, so that the clock can be held to that run: 1.98 tok/s exact, 3.79 at lean 1, 6.27 resident.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "split"))
import placement as P  # noqa: E402
import rung1d as D  # noqa: E402

CARD, HOST, MEMBER = 2, 27, 25
RIG = CARD + HOST
#: texts no placement was ranked on: rung1d.TESTS that have logits and are long enough to score
TEXTS = ("lean_code2", "lean_prose2", "wiki", "mineral_long")
WARM = 256  # tokens that fill the slots before anything is counted
#: name -> (FIRST, EACH, REST) in ms. A lone packed expert into a host slot took 2.49 ms (1.10 to read, 1.37 on the card and back), and with three always in
#: flight they came at 0.99 each. A layer's n misses go together into an idle pipeline: n reads and one tail. middle: a tenth more beside the CPU's experts
SPEEDS = {"fast": (1.3, 0.95, 20.0), "middle": (1.5, 1.1, 22.0), "slow": (1.8, 1.35, 28.0)}
#: the served configs' chunks of 128 KiB: a lone one 2.56 (1.41 and 1.13), three in flight 1.20 each
CHUNK_128 = (1.3, 1.33, 22.0)
LONE_RAW = 1.2  # ms: one raw expert read into host memory took 1.43 at 128 KiB and 1.14 at 512
#: today's shape by the same clock: a load from the RAM cache or the drive is 0.725 ms of link (rung1d.WINDOW)
_ROUTER = None


def layer_ms(misses, member, host, first, each, lone=None):
    turn = np.where(member > 0, 1.07 + 0.054 * member, 0.0)
    cpu = np.where(host > 0, 0.08 + 0.30 * host, 0.0)
    drive = np.where(misses > 0, first + each * misses + 0.36, 0.0)  # its last expert is computed after it arrives
    if lone is not None:
        drive = np.where(misses == 1, lone + 0.36, drive)
    return np.maximum.reduce([turn, cpu, drive])


def replay(job) -> dict:
    global _ROUTER
    path, model, held, slots, lean, ram = job
    log = P.read_log(path)
    n_l = len(log.layers)
    kw = {}
    raw = np.memmap(path.with_suffix(".logits"), np.float16, "r").reshape(-1, log.n_expert)[-len(log.layer) :]
    if _ROUTER is None:
        _ROUTER = P.read_router(P.read_model(model), log.layers)
    if lean == "resident":
        return resident(log, raw, held, slots)
    if lean:
        kw = dict(lean=lean, logits=raw.astype(np.float32), router=_ROUTER)
    rep = P.simulate(log, slots, remote=held, ram_slots=ram, **kw)
    at = slice(WARM * n_l, None)
    m, r = rep.loads[at].astype(float), rep.remote[at].astype(float)
    h = 8 - m - r
    row = {
        "text": path.stem, "slots": slots, "lean": lean, "misses": m.mean(), "member": r.mean(), "rig": h.mean(),
        "drive_a_token": (rep.loads[at].astype(float) - rep.ram_hits[at]).sum() / (len(m) / n_l),
        "layers_without_a_miss": float((m == 0).mean()),
    }  # fmt: skip
    if lean:
        row["swapped"] = float(rep.swapped[at].mean() / 8)
        row["kept"] = float(rep.kept[at].sum() / rep.own[at].sum())
    if ram:  # today's shape
        row["tok_s"] = {"middle": 1000 / (37 + D.layer_ms(m, r).mean() * n_l)}
    else:  # the card slots compute one of the rig's hits on average (the two hottest experts); the host the rest
        host = np.maximum(h - 1, 0)
        row["tok_s"] = {k: 1000 / (rest + layer_ms(m, r, host, f, e).mean() * n_l) for k, (f, e, rest) in SPEEDS.items()}
        first, each, rest = SPEEDS["middle"]
        row["tok_s"]["chunks of 128"] = 1000 / (CHUNK_128[2] + layer_ms(m, r, host, *CHUNK_128[:2]).mean() * n_l)
        row["tok_s"]["a lone miss raw"] = 1000 / (rest + layer_ms(m, r, host, first, each, LONE_RAW).mean() * n_l)
        row["share of layers by misses"] = [float((m == k).mean()) for k in range(4)] + [float((m >= 4).mean())]
    return row


def resident(log, raw, held, slots) -> dict:
    """The set at hand frozen after WARM exact tokens: what the router is left with."""
    n_l = len(log.layers)
    state = {}

    def look(r, li, s):
        if r == WARM * n_l:
            state["slots"] = [set(x) for x in s.slot_of]

    P.simulate(log, slots, remote=held, move=look)
    kept = own = 0.0
    swapped, n = 0, 0
    for li, b in enumerate(log.layers):
        lg = np.asarray(raw[li::n_l][WARM:], np.float32)
        p = _ROUTER.probs(lg)
        sel = p + _ROUTER.bias.get(b, 0)
        mask = np.full(log.n_expert, -np.inf, np.float32)
        mask[list(state["slots"][li] | set(held.get(b, ())))] = 0
        a, c = np.argsort(-sel, 1)[:, :8], np.argsort(-(sel + mask), 1)[:, :8]
        own += np.take_along_axis(p, a, 1).sum()
        kept += np.take_along_axis(p, c, 1).sum()
        swapped += sum(len(set(x) - set(y)) for x, y in zip(c.tolist(), a.tolist()))
        n += a.size
    return {"text": log.path.stem, "slots": slots, "lean": "resident", "misses": 0.0, "kept": float(kept / own), "swapped": swapped / n}


def cmd_place(a) -> None:
    """rung1d's rule for the served placement, at this shape's slots and budget."""
    model = P.read_model(a.model)
    cost = model.expert_bytes()
    D.SLOTS, D.BUDGET = RIG, MEMBER * sum(cost.values())
    a.allocation = "uneven"
    D.cmd_place(a)


def cmd_tiers(a) -> None:
    held, today = D.held_of(a.placement), D.held_of(a.today)
    paths = [a.logs / f"{t}.routing" for t in TEXTS]
    leans = (0.0, 0.5, 1.0, "resident")
    jobs = [(p, a.model, held, RIG, lean, 0) for lean in leans for p in paths]
    jobs += [(p, a.model, {}, RIG, lean, 0) for lean in leans[:3] for p in paths]
    jobs += [(p, a.model, today, 19, lean, 5278) for lean in leans for p in paths]
    with ProcessPoolExecutor(a.workers) as pool:
        rows = list(pool.map(replay, jobs))
    for r, j in zip(rows, jobs):
        r["shape"] = "today" if j[3] == 19 else "tiers" if j[2] else "tiers, no member"
        print(json.dumps(r, default=float), flush=True)
    a.out.write_text(json.dumps(rows, indent=1, default=float) + "\n")


def follow_one(job) -> dict:
    """One text with the member's set fixed and following (FOLLOW.md's rule, split/rung1e_follow.py), exact, over stretches of the text."""
    from rung1e_follow import Follow

    path, held, prior = job
    log = P.read_log(path)
    n_l = len(log.layers)
    start = np.zeros(prior.shape, bool)
    for i, b in enumerate(log.layers):
        start[i, held.get(b, [])] = True
    alone = P.simulate(log, RIG, keep_loaded=True)
    move = Follow(log, alone.loaded, start, prior)
    first, each, rest = SPEEDS["middle"]
    row = {"text": path.stem, "tokens": log.n_tokens}
    for name, rep in (("fixed", P.simulate(log, RIG, remote=held)), ("follows", P.simulate(log, RIG, remote=held, move=move))):
        m, r = rep.loads.astype(float), rep.remote.astype(float)
        ms = rest + layer_ms(m, r, np.maximum(8 - m - r - 1, 0), first, each).reshape(-1, n_l).sum(1)
        cut = {"128-384": slice(128, 384), "768-1280": slice(768, 1280), "all from 128": slice(128, None)}
        row[name] = {k: {"tok_s": 1000 / ms[v].mean(), "member": r.reshape(-1, n_l)[v].mean(), "misses": m.reshape(-1, n_l)[v].mean()} for k, v in cut.items() if log.n_tokens > (v.stop or 0)}
    row["swaps a token"] = len(move.named) / log.n_tokens
    return row


def cmd_follow(a) -> None:
    doc = json.loads(a.placement.read_text())
    prior = np.array([doc["follow"]["misses"][str(b)] for b in doc["model"]["expert_layers"]])
    held = D.held_of(a.placement)
    names = [*TEXTS, "build_b_think", "design_b"]  # the last two are in the ranking: the workload's own long turns
    with ProcessPoolExecutor(a.workers) as pool:
        for row in pool.map(follow_one, [(a.logs / f"{t}.routing", held, prior) for t in names]):
            print(f"{row['text']} ({row['tokens']} tokens), {row['swaps a token']:.1f} swaps a token")
            for k, x in row["fixed"].items():
                y = row["follows"][k]
                print(f"   tokens {k}: member {x['member']:.2f} to {y['member']:.2f}, misses {x['misses']:.2f} to {y['misses']:.2f}, tok/s {x['tok_s']:.2f} to {y['tok_s']:.2f}, {100 * (y['tok_s'] / x['tok_s'] - 1):+.1f} %")


def cmd_sweep(a) -> None:
    held = {b: set(v) for b, v in D.held_of(a.placement).items()}
    for ub in (512, 2048, 4096):
        got = []
        for path in sorted(a.logs.glob("*.routing")):
            log = P.read_routing(path, whole=True)
            n_l = len(log.layers)
            ids = log.ids.reshape(-1, n_l, log.n_used)
            for lo in range(0, len(ids) - ub + 1, ub):
                got.append(np.mean([len(np.unique(ids[lo : lo + ub, li])) for li in range(n_l)]))
        print(f"{ub}: {len(got)} micro-batches, distinct experts a layer {np.mean(got):.0f} ({min(got):.0f} to {max(got):.0f}) of {log.n_expert}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("place", "tiers", "follow", "sweep"))
    ap.add_argument("--logs", type=Path, required=True)
    ap.add_argument("--model", type=Path)
    ap.add_argument("--placement", type=Path)
    ap.add_argument("--today", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    {"place": cmd_place, "tiers": cmd_tiers, "follow": cmd_follow, "sweep": cmd_sweep}[a.what](a)


if __name__ == "__main__":
    main()
