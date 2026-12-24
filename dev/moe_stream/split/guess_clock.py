#!/usr/bin/env python3
"""A clock for the rig's loads and guesses, fitted on guess2's arms, to answer what the window did not run (guess_cards.py; RESULTS.md).

    guess_clock.py fit    --run DIR        the constants, from the sweep's arms (fixed set, exact)
    guess_clock.py ledger --run DIR        where the link's time goes under six arms
    guess_clock.py ask    --run DIR        recall against gain, the uploads' first 4 names or all 8, and the loader's own evictions

It replays the recorded routing through the loader's rules: slots, the RAM cache and its read-ahead pool, the guess source's quotas. Time: one link
that takes ``copy`` ms a load, one after another; a load not in RAM is ``read`` ms from the drive first, ``crowd`` more for every read under way; a
layer goes on when its last load is in and the member has answered, then computes for ``gap`` ms and ``drag`` for every ms of copying that runs meanwhile. An upload under way when a layer
arrives is not stopped: the layer's loads wait behind it.
"""

from __future__ import annotations

import argparse
import itertools
import json
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import guess_cards as G
import rung1d as D

RAM, POOL = 5278, 128
CONSTANTS = Path.home() / "tmp/rig_mac_split_20261222/guess/model/constants.json"
BLOCKS = range(1, 70)


class Clock:
    def __init__(self, routed, held, names, words, k, own_first=False, warm=None):
        self.r, self.held, self.names, self.k = routed, held, names, k
        self.w = {"uploads": 0, "top": 8, "reads": 0, "in_flight": 1, "lead": 0, "reads_from": 0, **words}  # fmt: skip
        self.own_first = (
            own_first  # a layer first keeps every expert it finds, then evicts
        )
        self.hot = {b: [0] * 384 for b in BLOCKS}
        self.slot = {b: {} for b in BLOCKS}  # expert -> last use
        self.ahead = {b: {} for b in BLOCKS}
        self.ram = warm or OrderedDict()  # (block, expert) -> when its read ends
        self.pool: OrderedDict = OrderedDict()
        self.reads: list = []  # when the reads under way end
        self.done: dict = {}  # (block, expert) -> when its load is in
        self.waiting: list = []  # loads not on the link yet: [ready, order, key]
        self.link = self.busy = 0.0
        self.running: list = []  # the uploads ahead under way
        self.n = dict.fromkeys(
            (
                "misses",
                "ahead",
                "used",
                "in time",
                "drive",
                "reads",
                "again",
                "free visits",
                "link busy",
                "idle in stalls",
                "idle in gaps",
                "nothing named",
            ),
            0,
        )
        self.order = self.calls = self.tick = 0

    # ------------------------------------------------ RAM and drive
    def read(self, key, t):
        self.reads = [e for e in self.reads if e > t]
        end = t + self.k["read"] + self.k["crowd"] * len(self.reads)
        self.reads.append(end)
        return end

    def fetch(self, key, t):
        """When the expert is in RAM, for a load."""
        if key in self.pool:
            end = self.pool.pop(key)
            self.ram[key] = end
        elif key in self.ram:
            self.ram.move_to_end(key)
        else:
            self.n["drive"] += 1
            self.ram[key] = self.read(key, t)
        while len(self.ram) > RAM - len(self.pool):
            self.ram.popitem(last=False)
        return max(t, self.ram.get(key, t))

    # ------------------------------------------------ the link
    def load(self, key, t):
        self.order += 1
        self.waiting.append([self.fetch(key, t), self.order, key])

    def serve(self, until):
        """Loads in the order they are ready, those that start before ``until``."""
        while self.waiting:
            ready, _, key = item = min(self.waiting)
            start = max(ready, self.link)
            if start >= until:
                return
            self.waiting.remove(item)
            self.link = start + self.k["copy"]
            self.done[key] = self.link
            self.spans.append((start, self.link))

    # ------------------------------------------------ slots
    def evict(self, b, keep):
        s = self.slot[b]
        if len(s) < 12:
            return True
        hot = self.hot[b]
        pick = [e for e in s if e not in keep and (b, e) not in self.pending]
        if not pick:
            return False
        v = min(pick, key=lambda e: (hot[e], s[e]))
        del s[v]
        self.ahead[b].pop(v, None)
        self.done.pop((b, v), None)
        return True

    def known(self, p, il, at):
        """The names of layer il when layer ``at`` is the last one done."""
        if self.names is None:
            return ()
        if il == at + 1 and "live" in self.names:
            return self.names["live"][p][il]
        if il <= at + self.w["lead"] and "rows" in self.names:
            return self.names["rows"][p][il]
        return ()

    def guess(self, p, at, t):
        """The next upload ahead; False when there is none."""
        n_l = len(self.r[0])
        for in_ram in (True, False):
            for il in range(at + 1, min(n_l, at + 1 + max(1, self.w["lead"]))):
                row = self.known(p, il, at)
                row = row[: self.w["reads_from"] or len(row)]
                for e in row[: self.w["top"]]:
                    if e < 0 or e in self.slot[il] or e in self.held[il]:
                        continue
                    if in_ram and (il, e) not in self.ram and (il, e) not in self.pool:
                        continue
                    if not self.evict(il, set(row)):
                        break
                    self.tick += 1
                    self.slot[il][e] = self.tick
                    self.ahead[il][e] = True
                    self.pending.add((il, e))
                    self.load((il, e), t)
                    self.running.append((il, e))
                    self.n["ahead"] += 1
                    return True
        return False

    def run(self):
        t = 0.0
        self.pending: set = set()
        ms = np.zeros(len(self.r))
        self.stall = 0.0
        turn = lambda n: 0.31 + 0.76 + 0.054 * n if n else 0.0  # noqa: E731
        w = self.w
        for p, layers in enumerate(self.r):
            t0 = t
            self.spans = []
            t += self.k["head"]
            for b in BLOCKS:
                # the reads ahead, before this layer's loads
                n = 0
                for il in range(b + 1, min(len(layers), b + 1 + max(1, w["lead"]))):
                    row = self.known(p, il, b)
                    for e in row[w["reads_from"] if len(row) > 8 else 0 :]:
                        if n >= w["reads"]:
                            break
                        key = (il, e)
                        if e < 0 or e in self.slot[il] or e in self.held[il] or key in self.ram or key in self.pool:  # fmt: skip
                            continue
                        self.pool[key] = self.read(key, t)
                        while len(self.pool) > POOL:
                            self.pool.popitem(last=False)
                        self.n["reads"] += 1
                        n += 1
                self.serve(t)
                mine = [e for e in layers[b] if e not in self.held[b]]
                hot = self.hot[b]
                for e in layers[b]:
                    if e in self.held[b]:
                        continue
                    hot[e] += 1
                self.calls += 1
                if self.calls % (64 * 69) == 0:
                    self.hot = {q: [h >> 1 for h in v] for q, v in self.hot.items()}
                    hot = self.hot[b]
                keep = set(e for e in mine if e in self.slot[b]) if self.own_first else set()  # fmt: skip
                there = set(self.slot[b])
                self.n["in time"] += sum(self.ahead[b].get(e, False) and self.done.get((b, e), 0.0) <= t for e in mine)  # fmt: skip
                for e in mine:
                    if e in self.slot[b]:
                        if self.ahead[b].pop(e, None):
                            self.n["used"] += 1
                            self.n["misses"] += 1
                    else:
                        self.n["again"] += e in there
                        while not self.evict(b, keep):
                            self.pending -= {x for x in self.pending if x[0] == b and x[1] not in keep}  # fmt: skip
                        self.slot[b][e] = 0
                        self.n["misses"] += 1
                        self.pending.add((b, e))
                        self.load((b, e), t)
                    keep.add(e)
                if any((b, e) in self.pending and (b, e) not in self.done for e in mine):  # fmt: skip
                    self.serve(float("inf"))
                end = max([t, *(self.done.get((b, e), 0.0) for e in mine)])
                for e in mine:
                    self.pending.discard((b, e))
                    self.done.pop((b, e), None)
                    self.tick += 1
                    self.slot[b][e] = self.tick
                self.running = [x for x in self.running if x[0] > b]
                self.stall += end - t
                self.n["free visits"] += end == t
                over = lambda x, y: sum(max(0.0, min(q, y) - max(p_, x)) for p_, q in self.spans)  # noqa: E731  # fmt: skip
                self.n["idle in stalls"] += end - t - over(t, end)
                go = max(end, t + turn(len(layers[b]) - len(mine)))
                # uploads ahead while the layer computes
                left, now, after = w["uploads"], end, go + self.k["gap"]
                copied = max(0.0, self.link - end)
                while True:
                    self.running = [x for x in self.running if self.done.get(x, 1e18) > now]  # fmt: skip
                    for x in [x for x in self.pending if self.done.get(x, 1e18) <= now]:
                        self.pending.discard(x)
                    while left > 0 and len(self.running) < w["in_flight"] and self.guess(p, b, now):  # fmt: skip
                        left -= 1
                    before = self.link
                    self.serve(after)
                    copied += max(0.0, self.link - max(before, now))
                    ends = [self.done[x] for x in self.running if x in self.done]
                    if left <= 0 or not ends or min(ends) >= after:
                        break
                    now = max(now, min(ends))
                self.n["idle in gaps"] += after - end - over(end, after)
                self.n["nothing named"] += (
                    left > 0 and len(self.running) < w["in_flight"]
                )
                t = after + self.k["drag"] * min(copied, after - end)
            ms[p] = t - t0
            self.n["link busy"] += sum(q - p_ for p_, q in self.spans)
        return ms


def material(run: Path, step: str = "sweep", text: str = "turn") -> tuple:
    routed = G.read_table(run / f"{step}.{text}.record.routed")
    placement = G.HERE.parents[2] / "llmvp/split_placements/mimo-v2.6-pro-rl.b17072674360.96g.json"
    held = {b: frozenset(ids) for b, ids in D.held_of(placement).items()}
    live = G.free(routed, False, 1, 8)
    return routed, {b: held.get(b, frozenset()) for b in BLOCKS}, live


def names_of(
    run: Path, arm: str, routed, live, step="sweep", text="turn"
) -> dict | None:
    words = G.ARMS[arm]
    out = {}
    if arm in G.BASELINES or "lookahead" in words:
        out["live"] = live.tolist()
    if "make" in words:
        out["rows"] = G.read_table(run / f"{step}.{text}.{arm}.guesses").tolist()
    return out


def one(job) -> dict:
    routed, held, names, words, k, own_first = job
    r = routed.tolist()
    # the arm before left the RAM cache as the text's end does
    first = Clock(r, held, None, {}, k)
    first.run()
    c = Clock(r, held, names, words, k, own_first, warm=first.ram)
    for v in c.ram:
        c.ram[v] = 0.0
    ms = c.run()
    n = len(r)
    return {"ms": float(ms.mean()), "stall": c.stall / n, **{a: b / n for a, b in c.n.items()}}  # fmt: skip


def words_of(arm: str) -> dict:
    return dict(G.TODAY) if arm in G.BASELINES else {a: b for a, b in G.ARMS[arm].items() if a not in ("make", "lookahead")}  # fmt: skip


def measured(run: Path, arm: str) -> dict:
    row = json.loads((run / f"sweep.turn.{arm}.json").read_text())
    c, n = {a: b - row["before"][a] for a, b in row["after"].items()}, row["tokens"]
    ms = np.mean([float(ln.split()[0]) for ln in (run / f"sweep.turn.{arm}.steps").read_text().splitlines()])  # fmt: skip
    return {"ms": ms, "stall": c["stall_us"] / 1000 / n, "misses": c["misses"] / n, "ahead": c["ahead"] / n, "used": c["ahead_used"] / n, "drive": (c["ram_loads"] - c["ram_hits"]) / n, "reads": c["reads"] / n}  # fmt: skip


FIT = ("today", "d2", "d3", "head1", "k1", "k2", "k3", "k1w", "k2w", "k3w", "sure80", "free2", "free3", "head3", "head3.right", "head3.wrong-up", "head3.wrong-read")  # fmt: skip


def cmd_fit(a) -> None:
    routed, held, live = material(a.run)
    want = {arm: measured(a.run, arm) for arm in FIT}
    want["today"]["ms"] = np.mean([measured(a.run, x)["ms"] for x in G.BASELINES])
    k = {"copy": 0.75, "read": 2.5, "crowd": 0.2, "gap": 0.4, "drag": 0.3, "head": 4.0}
    steps = {"copy": 0.05, "read": 0.5, "crowd": 0.1, "gap": 0.05, "drag": 0.1, "head": 2.0}  # fmt: skip
    jobs_of = lambda k, arms: [(routed, held, names_of(a.run, arm, routed, live), words_of(arm), k, False) for arm in arms]  # noqa: E731  # fmt: skip

    def cost(got):
        return float(np.mean([(got[x]["ms"] - want[x]["ms"]) ** 2 + 0.25 * (got[x]["stall"] - want[x]["stall"]) ** 2 for x in got]))  # fmt: skip

    with ProcessPoolExecutor(a.workers) as pool:

        def tries(ks):
            flat = list(pool.map(one, itertools.chain(*(jobs_of(q, FIT) for q in ks))))
            return [dict(zip(FIT, flat[i * len(FIT) :])) for i in range(len(ks))]

        best = tries([k])[0]
        for r in range(a.rounds):
            cands = [{**k, n: max(0.0, k[n] + s * d)} for n, d in steps.items() for s in (-1, 1)]  # fmt: skip
            got = tries(cands)
            i = int(np.argmin([cost(g) for g in got]))
            if cost(got[i]) < cost(best):
                k, best = cands[i], got[i]
            else:
                steps = {n: d / 2 for n, d in steps.items()}
            print(r, round(cost(best) ** 0.5, 2), {n: round(v, 3) for n, v in k.items()}, flush=True)  # fmt: skip
    CONSTANTS.parent.mkdir(parents=True, exist_ok=True)
    CONSTANTS.write_text(json.dumps(k))
    base = best["today"]["ms"]
    print("| arm | gain: cards | clock | stall: cards | clock | ahead, used: cards | clock | loads from the drive: cards | clock | misses: cards | clock |\n" + "|---" * 11 + "|")  # fmt: skip
    for x in FIT:
        g, m = best[x], want[x]
        print(f"| {x} | {100 * (want['today']['ms'] / m['ms'] - 1):+.1f} % | {100 * (base / g['ms'] - 1):+.1f} % | {m['stall']:.0f} | {g['stall']:.0f} | {m['ahead']:.0f}, {m['used']:.0f} | {g['ahead']:.0f}, {g['used']:.0f} | {m['drive']:.0f} | {g['drive']:.0f} | {m['misses']:.0f} | {g['misses']:.0f} |")  # fmt: skip
    print("again (evicted by the layer that needs it), a token:", {x: round(best[x]["again"], 1) for x in ("today", "d3", "head3.right")})  # fmt: skip


def synthetic(
    routed, named: float, precise: float = 1.0, together: bool = False, seed: int = 0
) -> list:
    """Names three ahead: each expert a layer uses is named with the chance ``named`` (``together``: all of a visit's or none), and behind the
    right ones as many wrong ones as make ``precise`` of all names right."""
    rng = np.random.default_rng(seed)
    out = []
    use = [np.bincount(routed[:, il].ravel(), minlength=384) if il else None for il in range(routed.shape[1])]  # fmt: skip
    draw = [
        None if u is None else G.BY_USE * u / u.sum() + (1 - G.BY_USE) / 384
        for u in use
    ]
    for layers in routed:
        rows = [[]]
        for il in range(1, len(layers)):
            true = layers[il]
            hit = true[rng.random(8) < named] if not together else true[: 8 * (rng.random() < named)]  # fmt: skip
            extra = rng.poisson(len(hit) * (1 / precise - 1))
            p = draw[il].copy()
            p[true] = 0
            wrong = (
                rng.choice(384, extra, replace=False, p=p / p.sum()) if extra else []
            )
            rows.append([int(e) for e in (*hit, *wrong)])
        out.append(rows)
    return out


def cmd_ask(a) -> None:
    routed, held, live = material(a.run)
    k = json.loads(CONSTANTS.read_text())
    wide = {"lead": 3, "uploads": 3, "top": 8, "reads": 4, "in_flight": 2}
    jobs, keys = [], []

    def ask(key, names, words):
        for own in (False, True):
            jobs.append((routed, held, names, words, k, own))
            keys.append((key, own))

    for arm in ("today", "d3", "head1", "k2", "k2w", "sure80", "head3", "head3.right"):
        ask(arm, names_of(a.run, arm, routed, live), words_of(arm))
    for arm in ("sure80", "head3", "head3.right"):
        ask(f"{arm}, uploads from all its names", names_of(a.run, arm, routed, live), {**words_of(arm), "top": 8})  # fmt: skip
    for depth in (1, 2, 3):  # arms the window did not have
        rows = {"rows": G.head(routed, 384, depth).tolist()}
        ask(f"the head {depth} ahead, wide, uploads from all its names", rows, {**wide, "lead": depth})  # fmt: skip
    for q in (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1.0):
        for pr in (1.0, 0.95, 0.9, 0.8, 0.7):
            for seed in range(2):
                ask(("spread", q, pr, seed), {"rows": synthetic(routed, q, pr, seed=seed)}, wide)  # fmt: skip
        for seed in range(2):
            ask(("whole layers", q, 1.0, seed), {"rows": synthetic(routed, q, together=True, seed=seed)}, wide)  # fmt: skip
    with ProcessPoolExecutor(a.workers) as pool:
        got = dict(zip(keys, pool.map(one, jobs)))
    base = {own: got["today", own]["ms"] for own in (False, True)}
    gain = lambda key, own: 100 * (base[own] / np.mean([got[x, own]["ms"] for x in key]) - 1)  # noqa: E731  # fmt: skip
    print(f"today with the loader's eviction put right: {100 * (base[False] / base[True] - 1):+.1f} %")  # fmt: skip
    print("| arm | gain | sent ahead, used | loads of what the layer itself had evicted | gain with the eviction put right, over today with it put right |\n|---|---|---|---|---|")  # fmt: skip
    for key in dict.fromkeys(x for x, _ in keys if isinstance(x, str)):
        g = got[key, False]
        print(f"| {key} | {gain([key], False):+.1f} % | {g['ahead']:.0f}, {g['used']:.0f} | {g['again']:.1f} | {gain([key], True):+.1f} % |")  # fmt: skip
    for own in (False, True):
        print("\nGain by the share of a layer's experts named (rows) and the share of names that are right; the loader " + ("with its eviction put right" if own else "as it is"))  # fmt: skip
        print("| named | 100 % right | 95 % | 90 % | 80 % | 70 % | 100 % right, whole layers or none |\n|---|---|---|---|---|---|---|")  # fmt: skip
        for q in (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1.0):
            cells = [gain([("spread", q, pr, s) for s in range(2)], own) for pr in (1.0, 0.95, 0.9, 0.8, 0.7)] + [gain([("whole layers", q, 1.0, s) for s in range(2)], own)]  # fmt: skip
            print(
                f"| {100 * q:.0f} % | "
                + " | ".join(f"{c:+.1f} %" for c in cells)
                + " |"
            )


def cmd_ledger(a) -> None:
    """Where the link's time goes, a token."""
    routed, held, live = material(a.run)
    k = json.loads(CONSTANTS.read_text())
    arms = ("today", "k2w", "sure80", "head3", "head3.right", "d3")
    jobs = [(routed, held, names_of(a.run, x, routed, live), words_of(x), k, False) for x in arms]  # fmt: skip
    with ProcessPoolExecutor(a.workers) as pool:
        rows = list(pool.map(one, jobs))
    print("| arm | ms a token | loads | the link busy, ms | idle in a layer's wait, ms | idle while layers compute, ms | gaps with nothing named to send, of 69 | sent ahead | used | in before their layer came | layers that did not wait, of 69 |\n" + "|---" * 11 + "|")  # fmt: skip
    for x, g in zip(arms, rows):
        print(f"| {x} | {g['ms']:.0f} | {g['link busy'] / k['copy']:.0f} | {g['link busy']:.0f} | {g['idle in stalls']:.0f} | {g['idle in gaps']:.0f} | {g['nothing named']:.0f} | {g['ahead']:.0f} | {g['used']:.0f} | {g['in time']:.0f} | {g['free visits']:.0f} |")  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("what", choices=("fit", "ask", "ledger"))
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--rounds", type=int, default=14)
    a = ap.parse_args()
    {"fit": cmd_fit, "ask": cmd_ask, "ledger": cmd_ledger}[a.what](a)


if __name__ == "__main__":
    main()
