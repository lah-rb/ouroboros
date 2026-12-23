#!/usr/bin/env python3
"""Rung 1e, part three: the lookahead as a scheduler over devices, scored offline. Nothing here is built.

    rung1e_devices.py calibrate --logs DIR --model GGUF --log LOG --placement OLD --out F.json
    rung1e_devices.py policies  --logs DIR --model GGUF --costs F.json --rate R --latency MS --out F.json
    rung1e_devices.py moving    --logs DIR --model GGUF --costs F.json --rate R --latency MS --out F.json
    rung1e_devices.py leaned    --logs DIR --model GGUF --costs F.json --placement P.json --rate R --latency MS --tokens N --out F.json
    rung1e_devices.py oracle    --logs DIR --model GGUF --log LOG --placement OLD --costs F.json --rate R --latency MS --out F.json

The replay of placement.py counts loads. Which device should take a guess is a question of time, so this one keeps a clock for each
device: the links to the cards (one load after another, ``upload`` ms each), the rig's drive (a load that is not in RAM starts ``drive`` ms
later), the member (its turn: rung1d's WINDOW), the member's drive (``rate`` experts a second, none sooner than ``latency`` ms). A layer visit is:
the routing; the demand loads and the member's turn, side by side; then the cards compute for T0 / layers, while the links carry what was
guessed. A guess still on the links when the next layer's loads start delays them, which is what a second guess was measured to do.

``calibrate`` fits ``upload``, ``drive`` and ``begin`` (how far into the cards' work an upload ahead starts) to the first card window's three
speeds and to what the four settings of the guessing paths were measured to be worth on one machine (dev/moe_stream/README.md steps 21 to
23): seven figures, three constants.

A guess's chance of being right is learnt as the rig could learn it: by depth and rank, from the guesses of that rank that nobody held,
over the text so far.
"""

from __future__ import annotations

import argparse
import json
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

import placement as P
import rung1d as D
import rung1e as E

DEPTHS, GUESSES = 3, 12


@dataclass(frozen=True)
class Policy:
    """What happens to a layer's guesses. The quotas are the loader's: ``ahead`` uploads from the top ``ahead_top``, ``reads`` drive
    reads into RAM from the top ``reads_top``. ``swap_gib``: the member's swapping section, taken from its budget; ``depths``: the
    guesses it gets. ``arbiter``: each guess goes where it is expected to save most, and nowhere if nowhere saves; the
    devices it may use are the links and RAM, and the member's section if there is one. ``guess_slot``: the uploads ahead have one of the
    layer's slots to themselves, and the cache one fewer. ``lead``: a predictor instead of the lookahead (``run``'s ``known``), which knows the experts of
    the layers up to ``lead`` further on in this token (a whole token's layers: the next token's as well); its loads go into every
    moment the links are idle (``to_links``), nearest layer first, and to the member's section if there is one. Without ``to_links`` the rig's own quotas go on as today."""

    ahead: int = 1
    ahead_top: int = 4
    reads: int = 2
    reads_top: int = 8
    swap_gib: float = 0.0
    depths: tuple = ()
    arbiter: bool = False
    guess_slot: bool = False
    lead: int = 0
    to_links: bool = False


@dataclass(frozen=True)
class Costs:
    upload: float = 0.8
    drive: float = 0.5
    begin: float = 0.0
    rate: float = 350.0
    latency: float = 3.0
    slots: int = D.SLOTS
    ram: int = D.RAM_SLOTS
    paced: bool = False  # the member's time by how soon it is asked again
    t0_ms: float = D.WINDOW["t0_ms"]
    depth_ms: float = 0.01  # the cards' cost of one more lookahead a layer


def run(ids, layer_index, guesses, n_l, static, pol: Policy, c: Costs, first: int = 0, known=None, moves=None, lean=None, follow=None) -> dict:  # fmt: skip
    """ids [visits, used], guesses [visits, 3, 12] of the visit's own layer's input; static: a set a layer, or None. known
    [visits, used]: what a predictor says each visit's experts will be. moves {token: [(new, old)]}: rung1e.Session's swaps
    of the member's set, as layer x 384 + expert, in force from that token. lean: a Lean, which chooses each
    visit's experts again for what is at hand. follow: a Following, which moves the member's set by what it sees."""
    w = D.WINDOW
    n, k = ids.shape
    rows, li_of = ids.tolist(), layer_index.tolist()
    compute = c.t0_ms / n_l + (c.depth_ms * max(0, max(pol.depths, default=1) - 1))
    member = static is not None
    static = static or [set() for _ in range(n_l)]
    cache = c.slots - (1 if pol.guess_slot else 0)
    slots: list = [{} for _ in range(n_l)]  # expert -> [last use, ready at]
    spare: list = [None] * n_l  # the guess slot: (expert, ready at)
    hot = np.zeros((n_l, 384), np.int64)
    ram: OrderedDict = OrderedDict()  # (layer, expert) -> ready at
    swap: OrderedDict = OrderedDict()
    room = int(pol.swap_gib * (1 << 30) // E.EXPERT_BYTES)
    now = link = ssd = 0.0
    pace, use = 2.5, 0
    hits = np.full((DEPTHS, GUESSES), 2.0)  # a prior of 2 in 4 for every rank
    seen = np.full((DEPTHS, GUESSES), 4.0)
    asked: dict = {}  # visit -> [(depth, rank, expert)]: guesses nobody held, to be judged there
    tot = dict.fromkeys(
        ("loads", "drive loads", "slot hits", "ahead sent", "ahead right", "ram sent", "ram right", "swap sent", "swap right",
         "swap uses", "static uses", "none", "stall", "member", "links", "after"), 0.0)  # fmt: skip
    start_ms, visits = 0.0, 0
    last_reply, weight = 0.0, 0.0
    guessed_up: dict = {}
    guessed_ram: set = set()
    told = known.tolist() if known is not None else None
    frontier = {"links": 0, "swap": 0}  # the first visit whose predicted experts have not all been dealt with

    def victim(li, keep):
        s = slots[li]
        return min((e for e in s if e not in keep), key=lambda e: (hot[li, e], s[e][0]))

    def ram_put(key, ready):
        ram[key] = ready
        ram.move_to_end(key)
        if len(ram) > c.ram:
            ram.popitem(last=False)

    for r in range(n):
        li, row = li_of[r], rows[r]
        if moves and li == 0:
            for new, old in moves.get(r // n_l, ()):
                static[new // 384].add(new % 384)
                static[old // 384].discard(old % 384)
        count = r >= first
        if r == first:
            start_ms = now
        if follow is not None and li == 0:
            follow.boundary(static)
        if lean is not None:
            at_hand = [*slots[li], *(spare[li][:1] if spare[li] is not None else ())]
            if lean.favour:
                at_hand += [*static[li], *(e for at, e in swap if at == li)]
            row, share = lean.choose(r, li, at_hand)
            rows[r] = row
            weight += share if count else 0.0
        if follow is not None:
            follow.observe(li, row)
        for d, g, e in asked.pop(r, ()):
            seen[d, g] += 1
            hits[d, g] += e in row
        hot[li, row] += 1
        if (r + 1) % (P.DECAY_TOKENS * n_l) == 0:
            hot >>= 1
        s, fixed = slots[li], static[li]
        mine, local, wait = 0, [], now
        for e in row:
            key = (li, e)
            if e in fixed:
                mine += 1
            elif key in swap:
                mine += 1
                wait = max(wait, swap[key])
                swap.move_to_end(key)
                tot["swap uses"] += count
            else:
                local.append(e)
        end = now
        if mine:
            if c.paced:  # rung 2b: 0.30 + 0.044 n asked back to back, 0.76 + 0.054 n every 2 ms
                gap = min(1.0, max(0.0, now - last_reply) / 2.0)
                end = wait + w["wire_ms"] + 0.30 + 0.46 * gap + (0.044 + 0.010 * gap) * mine  # fmt: skip
            else:
                end = wait + w["wire_ms"] + w["c0_ms"] + w["c1_ms"] * mine
            last_reply = end
        member_end = end
        load = []
        kept = set(local)
        for e in local:
            if spare[li] is not None and spare[li][0] == e:  # the guess joins the cache, the coldest makes room
                s[e] = [0, spare[li][1]]
                spare[li] = None
                if len(s) > cache:
                    del s[victim(li, kept)]
            if e in s:
                end = max(end, s[e][1])
            else:
                load.append(e)
        up = guessed_up.pop(r, ())
        tot["ahead right"] += count * sum(e in row for e in up)
        ready = []
        for e in load:
            key = (li, e)
            if key in ram:
                ready.append((ram[key], e, 0))
                if key in guessed_ram:
                    tot["ram right"] += count
            else:
                ready.append((now + c.drive, e, 1))
            guessed_ram.discard(key)
        if load:
            t = max(now, link)
            for at, e, drive in sorted(ready):
                t = max(t, at) + c.upload
                if len(s) >= cache:
                    del s[victim(li, kept)]
                s[e] = [0, t]
                ram_put((li, e), at)
                tot["drive loads"] += count * drive
            link = t
            end = max(end, t)
        for e in local:
            use += 1
            s[e][0] = use
        if count:
            visits += 1
            tot["loads"] += len(load)
            tot["slot hits"] += len(local) - len(load)
            tot["static uses"] += mine
            tot["none"] += not mine
            tot["stall"] += end - now
            tot["member"] += member_end - now
            tot["after"] += max(0.0, member_end - max(now, link if load else now))
        routed, now = now, end
        if told is not None:
            token_end = (r // n_l + 1) * n_l
            last = min(n, token_end + n_l if pol.lead >= n_l else min(token_end, r + pol.lead + 1))  # fmt: skip
            if pol.to_links:
                # a layer's slots are its own: a visit's loads may start once the layer's visit before it has been
                link = max(link, routed if load or not local else routed + c.begin)
                v = max(frontier["links"], r + 1)
                while v < min(last, r + n_l) and link < now + compute:
                    to, want = li_of[v], set(told[v])
                    e = next((e for e in told[v] if e not in static[to] and e not in slots[to] and (to, e) not in swap), None)  # fmt: skip
                    if e is None or len(want & slots[to].keys()) >= cache:
                        v += 1
                        continue
                    if len(slots[to]) >= cache:
                        del slots[to][victim(to, want)]
                    if (to, e) not in ram:
                        link = max(link, routed + c.drive)
                    ram_put((to, e), ram.get((to, e), link))
                    link += c.upload
                    slots[to][e] = [use, link]
                    guessed_up.setdefault(v, []).append(e)
                    tot["ahead sent"] += count
                frontier["links"] = v
            if room:
                v = max(frontier["swap"], r + 1)
                while v < last:
                    to, due = li_of[v], routed + (v - r) * pace
                    full = False
                    for e in told[v]:
                        key = (to, e)
                        if e in static[to] or key in swap or e in slots[to]:
                            continue
                        begin = max(routed, ssd)
                        arrive = begin + max(1000 / c.rate, c.latency)
                        if arrive > due:
                            full = begin > due  # the drive is busy past this visit: look further on
                            continue
                        if begin > now + compute:  # it can be asked for at the next layer as well
                            full = None
                            break
                        ssd = begin + 1000 / c.rate
                        while len(swap) >= room:
                            swap.popitem(last=False)
                        swap[key] = arrive
                        tot["swap sent"] += count
                        tot["swap right"] += count * (e in rows[v])
                    if full is None:
                        break
                    v += 1
                frontier["swap"] = v
            if pol.to_links:
                now += compute
                pace += 0.02 * (now - routed - pace)
                continue
        # --- the guesses, made from this layer's input
        sent_up = sent_reads = 0
        for d in range(1, DEPTHS + 1):
            to = li + d
            if to >= n_l or r + d >= n or (d > 1 and d not in pol.depths):
                break
            ts, tf, tr = slots[to], static[to], r + d
            near = d == 1
            for g, e in enumerate(guesses[r, d - 1].tolist()):
                key = (to, e)
                if e in tf or key in swap or e in ts or (spare[to] is not None and spare[to][0] == e):  # fmt: skip
                    continue
                asked.setdefault(tr, []).append((d - 1, g, e))
                p = hits[d - 1, g] / seen[d - 1, g]
                in_ram = key in ram
                where = None
                begin = max(routed, ssd)
                arrive = begin + max(1000 / c.rate, c.latency)
                on_time = d in pol.depths and arrive <= routed + d * pace
                if pol.arbiter:
                    # links: what it saves if right, less how far it runs past the cards' work into the next layer's loads
                    over = max(0.0, max(link, now + c.begin) + c.upload - (now + compute))
                    values = {"swap": p * c.upload if on_time else 0.0}
                    if near:
                        values["links"] = p * c.upload - over - 0.03 * c.upload
                        values["ram"] = p * c.drive if not in_ram and sent_reads < 4 else 0.0  # fmt: skip
                    best = max(values, key=values.get)
                    floor = 0.25 * c.upload if best == "swap" else 0.02
                    where = best if values[best] > floor else None
                    if near and where == "swap" and values["links"] > floor and sent_up == 0:  # fmt: skip
                        where = "links"  # both serve it; the idle links cost nothing, the drive has other work
                else:
                    if near and g < pol.ahead_top and sent_up < pol.ahead:
                        where = "links"
                    elif near and g < pol.reads_top and not in_ram and sent_reads < pol.reads:  # fmt: skip
                        where = "ram"
                    elif on_time and p > 0.25:
                        where = "swap"
                if where == "links":
                    at = max(link, now + c.begin)
                    if not in_ram:
                        at = max(at, routed + c.drive)
                        ram_put(key, routed + c.drive)
                    link = at + c.upload
                    if pol.guess_slot:
                        spare[to] = (e, link)
                    else:
                        if len(ts) >= cache:
                            del ts[victim(to, ())]
                        ts[e] = [use, link]
                    guessed_up.setdefault(tr, []).append(e)
                    sent_up += 1
                    tot["ahead sent"] += count
                elif where == "ram":
                    ram_put(key, routed + c.drive)
                    guessed_ram.add(key)
                    sent_reads += 1
                    tot["ram sent"] += count
                elif where == "swap":
                    ssd = begin + 1000 / c.rate
                    while len(swap) >= room:
                        swap.popitem(last=False)
                    swap[key] = arrive
                    tot["swap sent"] += count
                    tot["swap right"] += count * (e in rows[tr])
        now += compute
        pace += 0.02 * (now - routed - pace)
    ms = (now - start_ms) / (visits / n_l)
    out = {f: v / visits for f, v in tot.items()}
    out["weight kept"] = weight / visits if lean is not None else 1.0
    out["swaps a token"] = follow.swaps / (visits / n_l) if follow is not None else 0.0
    out["links idle, ms a token"] = ms - n_l * c.upload * (out["loads"] + out["ahead sent"])
    return {**out, "ms": ms, "tok/s": 1000 / ms, "k": k, "member": out["member"] if member else 0.0}  # fmt: skip


class Lean:
    """The loader's routing lean on a text's logged logits (open loop: the logits are the exact run's)."""

    def __init__(self, path: Path, model: P.Model, blocks: list, amount: float, favour: bool) -> None:
        router = P.read_router(model, blocks)
        self.sigmoid = router.gating == "sigmoid"
        if not self.sigmoid:
            raise ValueError("this replay leans a sigmoid router only")
        n_e = model.n_expert
        self.bias = [router.bias.get(b, np.zeros(n_e, np.float32)) for b in blocks]
        raw = np.memmap(path.with_suffix(".logits"), np.float16, "r").reshape(-1, n_e)
        self.logits = raw[-P.read_log(path).n_tokens * len(blocks) :]
        self.up = np.exp(-amount)
        self.favour = favour

    def choose(self, r: int, li: int, at_hand) -> tuple:
        """The eight experts, best first, and the router's weight they keep of its own choice's."""
        odds = np.exp(-self.logits[r].astype(np.float32))
        plain = 1.0 / (1.0 + odds)
        p = plain.copy()
        idx = np.fromiter(at_hand, np.int64)
        p[idx] = 1.0 / (1.0 + odds[idx] * self.up)
        bias = self.bias[li]

        def top(v):
            t = np.argpartition(-v, 8)[:8]
            return t[np.argsort(-v[t], kind="stable")]

        got = top(p + bias)
        return got.tolist(), float(plain[got].sum() / plain[top(plain + bias)].sum())


class Following:
    """src/llama-moe-follow.cpp in the loop: it sees the routing as it was chosen, a lean's too."""

    EVERY, HALF, PRIOR, MARGIN, MOST = 16, 512, 256.0, 1.0, 256

    def __init__(self, prior: np.ndarray, slots: int) -> None:
        self.prior, self.n_slots = self.PRIOR * prior, slots
        n_l, n_e = prior.shape
        self.seen, self.now = np.zeros((n_l, n_e)), np.zeros((n_l, n_e))
        self.hot = np.zeros((n_l, n_e), np.int64)
        self.shadow: list = [{} for _ in range(n_l)]  # expert -> last use
        self.tokens = self.visits = self.clock = self.swaps = 0
        self.coming: list = []

    def observe(self, li: int, row: list) -> None:
        self.hot[li, row] += 1
        self.visits += 1
        if self.visits % (P.DECAY_TOKENS * len(self.shadow)) == 0:
            self.hot >>= 1
        s, h = self.shadow[li], self.hot[li]
        for e in row:
            if e in s:
                continue
            self.now[li, e] += 1
            if len(s) >= self.n_slots:
                del s[min((x for x in s if x not in row), key=lambda x: (h[x], s[x]))]
            s[e] = 0
        for e in row:
            self.clock += 1
            s[e] = self.clock

    def boundary(self, held: list) -> None:
        t, self.tokens = self.tokens, self.tokens + 1
        if t == 0 or t % self.EVERY:
            return
        for li, e in self.coming:
            held[li].add(e)
        self.seen = self.seen * 0.5 ** (self.EVERY / self.HALF) + self.now
        self.now[:] = 0
        score, out = self.prior + self.seen, []
        for li, mine in enumerate(held):
            mask = np.zeros(score.shape[1], bool)
            mask[list(mine)] = True
            has, lacks = np.flatnonzero(mask), np.flatnonzero(~mask)
            worst = has[np.argsort(score[li, has], kind="stable")]
            best = lacks[np.argsort(-score[li, lacks], kind="stable")]
            n = min(len(worst), len(best))
            gain = score[li, best[:n]] - score[li, worst[:n]]
            out += [(float(gain[j]), li, int(best[j]), int(worst[j])) for j in range(int((gain > self.MARGIN).sum()))]  # fmt: skip
        out.sort(key=lambda v: -v[0])
        out = out[: self.MOST]
        self.swaps += len(out)
        for _, li, _, old in out:
            held[li].discard(old)
        self.coming = [(li, new) for _, li, new, _ in out]


def text_of(path: Path) -> tuple:
    log = P.read_log(path)
    n_l = len(log.layers)
    g = np.fromfile(path.with_suffix(".guesses"), np.int16).reshape(-1, DEPTHS, GUESSES)[-len(log.layer) :]  # fmt: skip
    return log.ids, np.searchsorted(log.layers, log.layer), g, n_l


def sets(held: dict | None):
    return None if held is None else [set(int(e) for e in held[b]) for b in sorted(held)]  # fmt: skip


def one(job) -> dict:
    path, held, pol, costs = job
    return run(*text_of(path), sets(held), pol, costs)


NO_GUESS = Policy(ahead=0, reads=0)


def predictor(ids: np.ndarray, layer_index: np.ndarray, n_l: int, accuracy: float) -> np.ndarray:
    """What a predictor says that names ``accuracy`` of a visit's experts; in the others' places, experts drawn by how often the
    layer uses them."""
    rng = np.random.default_rng(20261222)
    out = ids.copy()
    if accuracy >= 1.0:
        return out
    wrong = rng.random(ids.shape) >= accuracy
    for li in range(n_l):
        rows = np.flatnonzero(layer_index == li)
        use = np.bincount(ids[rows].ravel(), minlength=384).astype(float)
        w = wrong[rows]
        block = out[rows]
        block[w] = rng.choice(384, int(w.sum()), p=use / use.sum())
        out[rows] = block
    return out


def reference_text(model, path: Path) -> tuple:
    """rung 1's log, whose router inputs give the guesses."""
    log = P.read_log(path)
    n_l = len(log.layers)
    guesses = np.full((len(log.layer), DEPTHS, GUESSES), -1, np.int32)
    for d, g in E.deep_guesses(model, log, (1, 2, 3)).items():
        # deep_guesses' rows are the guessed layer's; here they are the guessing layer's
        guesses[: len(g) - d, d - 1, : g.shape[1]] = g[d:]
    return log.ids, np.searchsorted(log.layers, log.layer), guesses, n_l


def cmd_calibrate(a) -> None:
    old = D.held_of(a.placement)
    model = P.read_model(a.model)
    ref = reference_text(model, a.log)
    n_l = ref[3]
    code = text_of(a.logs / "window_code.routing")
    today = Policy()
    first = 88 * n_l
    goal = {"code, alone": (code, None, 2.80, 0), "code, split": (code, old, 4.13, 0), "reference, split": (ref, old, 6.05, first)}  # fmt: skip
    paths = {"none": NO_GUESS, "read 2": Policy(ahead=0), "read 3": Policy(ahead=0, reads=3), "one ahead": Policy(), "two ahead": Policy(ahead=2, ahead_top=8)}  # fmt: skip
    worth = {("none", "read 2"): 5.0, ("none", "read 3"): 4.5, ("read 2", "one ahead"): 4.8, ("read 2", "two ahead"): 1.7}  # fmt: skip
    grid = [Costs(upload=u, drive=d, begin=b) for u in np.arange(0.70, 1.01, 0.05) for d in (0.0, 0.1, 0.2, 0.3, 0.5, 0.75) for b in (0.0, 0.15, 0.3)]  # fmt: skip
    fits = []
    with ProcessPoolExecutor(a.workers) as pool:
        futures = [
            (
                [pool.submit(run, *t, sets(h), today, c, f) for t, h, _, f in goal.values()],
                {n: pool.submit(run, *ref, None, p, replace(c, slots=17), first) for n, p in paths.items()},
            )
            for c in grid
        ]  # fmt: skip
        for c, (speeds, knobs) in zip(grid, futures):
            got = {k: (f.result()["tok/s"], t[2]) for (k, t), f in zip(goal.items(), speeds)}  # fmt: skip
            ms = {n: f.result()["ms"] for n, f in knobs.items()}
            gains = {f"{y} over {x}": (100 * (ms[x] / ms[y] - 1), v) for (x, y), v in worth.items()}  # fmt: skip
            miss = [100 * (g / m - 1) for g, m in got.values()] + [g - m for g, m in gains.values()]  # fmt: skip
            fits.append((float(np.sqrt(np.mean(np.square(miss)))), c, got, gains, ms))
    fits.sort(key=lambda f: f[0])
    for err, c, got, gains, _ in fits[:3]:
        print(f"upload {c.upload:.2f}, drive {c.drive:.2f}, begin {c.begin:.2f} ms: rms {err:.1f} points; " + ", ".join(f"{k} {g:.2f} ({m})" for k, (g, m) in got.items()) + "; " + ", ".join(f"{k} {g:+.1f} % ({m:+.1f})" for k, (g, m) in gains.items()))  # fmt: skip
    err, c, got, gains, ms = fits[0]
    a.out.write_text(json.dumps({"upload": c.upload, "drive": c.drive, "begin": c.begin, "rms": err, "speeds": got, "gains": gains, "ms at 17": ms}, indent=1) + "\n")  # fmt: skip


def one_moving(job) -> dict:
    path, held, prior, pol, costs = job
    moves = E.session_one((path, held, prior, E.SPECS["every 32, half-life 512, prior 256"], costs.rate))["moves"]  # fmt: skip
    return run(*text_of(path), sets(held), pol, costs, moves=moves)


def cmd_moving(a) -> None:
    """The session's clock under this clock model, alone and with the section."""
    cost = P.read_model(a.model).expert_bytes()
    fit = json.loads(a.costs.read_text())
    c = Costs(rate=a.rate, latency=a.latency, **{f: fit[f] for f in ("upload", "drive", "begin")})  # fmt: skip
    less = replace(c, rate=a.rate - 35)  # the session's own reads: about 7 a token at 5 tokens a second
    section = Policy(swap_gib=a.swap_gib, depths=(2, 3))
    with ProcessPoolExecutor(a.workers) as pool:
        tables = {n: t["misses"] for n, t in E.load_tables(pool, a.logs).items()}
        got = {}
        for n in tables:
            path = a.logs / f"{n}.routing"
            if not path.with_suffix(".guesses").exists():
                continue
            others = E.others_of(tables, n)
            prior = E.table_matrix(D.pooled(tables, others, cost)) / len({D.GROUPS[m] for m in others})  # fmt: skip
            full = D.rank(tables, others, cost)
            small = D.rank(tables, others, cost, budget=D.BUDGET - int(a.swap_gib * (1 << 30)))  # fmt: skip
            got[(n, "today")] = pool.submit(one, (path, full, Policy(), c))
            got[(n, "ranked on the text itself (the ceiling of a set that moves)")] = pool.submit(one, (path, D.rank(tables, [n], cost), Policy(), c))  # fmt: skip
            got[(n, "the section, 2 and 3 ahead")] = pool.submit(one, (path, small, section, c))  # fmt: skip
            got[(n, "the set follows the session")] = pool.submit(one_moving, (path, full, prior, Policy(), c))  # fmt: skip
            got[(n, "both")] = pool.submit(one_moving, (path, small, prior, section, less))  # fmt: skip
        got = {k: f.result() for k, f in got.items()}
    texts = list(dict.fromkeys(k[0] for k in got))
    base = E.group_mean({n: got[(n, "today")]["ms"] for n in texts})
    print("| the member | tok/s | against today | demand loads | asks none | worst text | best text |\n|---|---|---|---|---|---|---|")  # fmt: skip
    for arm in dict.fromkeys(k[1] for k in got):
        m = {f: E.group_mean({n: got[(n, arm)][f] for n in texts}) for f in ("ms", "loads", "none")}  # fmt: skip
        each = [100 * (got[(n, "today")]["ms"] / got[(n, arm)]["ms"] - 1) for n in texts]
        print(f"| {arm} | {1000 / m['ms']:.2f} | {100 * (base / m['ms'] - 1):+.1f} % | {m['loads']:.2f} | {100 * m['none']:.1f} % | {min(each):+.1f} % | {max(each):+.1f} % |")  # fmt: skip
    a.out.write_text(json.dumps([{"text": k[0], "arm": k[1], **g} for k, g in got.items()], indent=1) + "\n")  # fmt: skip


def leaned(job) -> dict:
    path, model_path, held, prior, pol, costs, amount, favour, tokens = job
    ids, li, g, n_l = text_of(path)
    n = min(len(ids), tokens * n_l)
    blocks = P.read_log(path).layers
    lean = Lean(path, P.read_model(model_path), blocks, amount, favour) if amount else None  # fmt: skip
    follow = Following(prior, costs.slots) if prior is not None else None
    return run(ids[:n], li[:n], g[:n], n_l, sets(held), pol, costs, lean=lean, follow=follow)  # fmt: skip


#: rung 4's lean stage (2026-12-23), code2 and prose2: tok/s at 17 slots and windows of 512
LEAN_STAGE = {
    (0.0, "alone"): (3.71, 3.51), (0.0, "not favoured"): (5.20, 5.32),
    (0.5, "alone"): (7.09, 6.27), (0.5, "not favoured"): (8.55, 8.41), (0.5, "favoured"): (9.09, 9.07),
    (1.0, "alone"): (10.30, 8.75), (1.0, "not favoured"): (11.44, 10.79), (1.0, "favoured"): (11.32, 11.01),
}  # fmt: skip


def cmd_leaned(a) -> None:
    """A set that follows and the section, exact and under a favoured lean of 0.5; first the clock against the lean stage."""
    cost = P.read_model(a.model).expert_bytes()
    fit = json.loads(a.costs.read_text())
    base = Costs(rate=a.rate, latency=a.latency, paced=True, **{f: fit[f] for f in ("upload", "drive", "begin")})  # fmt: skip
    today, section = Policy(), Policy(swap_gib=a.swap_gib, depths=(2, 3))
    shipped = D.held_of(a.placement)
    with ProcessPoolExecutor(a.workers) as pool:
        names = ("lean_code2", "lean_prose2")
        tried = {}
        for t0 in (15.0, 20.0, 25.0, 30.0):
            c = replace(base, slots=17, t0_ms=t0)
            for (amount, who), _ in LEAN_STAGE.items():
                for n in names:
                    tried[t0, amount, who, n] = pool.submit(leaned, (a.logs / f"{n}.routing", a.model, None if who == "alone" else shipped, None, today, c, amount, who == "favoured", 1024))  # fmt: skip
        tried = {k: f.result()["tok/s"] for k, f in tried.items()}
        off = {t0: float(np.sqrt(np.mean([(tried[t0, *k, n] / m - 1) ** 2 for k, v in LEAN_STAGE.items() for n, m in zip(names, v)]))) for t0 in (15.0, 20.0, 25.0, 30.0)}  # fmt: skip
        t0 = min(off, key=off.get)
        print(f"the lean stage by this clock, T0 {t0:.0f} ms (rms {100 * off[t0]:.0f} %; the others " + ", ".join(f"{k:.0f}: {100 * v:.0f}" for k, v in off.items()) + "):\n")  # fmt: skip
        print("| lean | arm | code2: replay (read) | prose2 |\n|---|---|---|---|")
        for (amount, who), v in LEAN_STAGE.items():
            print(f"| {amount} | {who} | " + " | ".join(f"{tried[t0, amount, who, n]:.2f} ({m})" for n, m in zip(names, v)) + " |", flush=True)  # fmt: skip

        tables = {n: t["misses"] for n, t in E.load_tables(pool, a.logs).items()}
        got = {}
        for n in tables:
            path = a.logs / f"{n}.routing"
            if not (path.with_suffix(".guesses").exists() and path.with_suffix(".logits").exists()):  # fmt: skip
                continue
            others = E.others_of(tables, n)
            prior = E.table_matrix(D.pooled(tables, others, cost)) / len({D.GROUPS[m] for m in others})  # fmt: skip
            full = D.rank(tables, others, cost)
            small = D.rank(tables, others, cost, budget=D.BUDGET - int(a.swap_gib * (1 << 30)))  # fmt: skip
            for amount in (0.0, 0.5):
                arms = {
                    "alone": (None, None, today), "fixed set": (full, None, today), "follows": (full, prior, today),
                    "section": (small, None, section), "both": (small, prior, section),
                }  # fmt: skip
                for arm, (held, pr, pol) in arms.items():
                    got[n, amount, arm] = pool.submit(leaned, (path, a.model, held, pr, pol, base, amount, True, a.tokens))  # fmt: skip
        got = {k: f.result() for k, f in got.items()}
    texts = list(dict.fromkeys(k[0] for k in got))
    kinds = {"MiMo's own turns": [n for n in texts if D.GROUPS[n] in D.MISSION], "other text": [n for n in texts if D.GROUPS[n] not in D.MISSION]}  # fmt: skip
    print("\n| text | lean | the member | tok/s | against its fixed set | demand loads a visit | member's experts | router weight kept | swaps a token |\n" + "|---" * 9 + "|")  # fmt: skip
    for kind, ns in kinds.items():
        for amount in (0.0, 0.5):
            fixed = E.group_mean({n: got[n, amount, "fixed set"]["ms"] for n in ns})
            for arm in ("alone", "fixed set", "follows", "section", "both"):
                m = {f: E.group_mean({n: got[n, amount, arm][f] for n in ns}) for f in ("ms", "loads", "static uses", "swap uses", "weight kept", "swaps a token")}  # fmt: skip
                print(f"| {kind} | {amount or 'exact'} | {arm} | {1000 / m['ms']:.2f} | {100 * (fixed / m['ms'] - 1):+.1f} % | {m['loads']:.2f} | {m['static uses']:.2f} | {100 * m['weight kept']:.2f} % | {m['swaps a token']:.1f} |")  # fmt: skip
    a.out.write_text(json.dumps([{"text": k[0], "lean": k[1], "arm": k[2], **g} for k, g in got.items()], indent=1) + "\n")  # fmt: skip


def cmd_policies(a) -> None:
    cost = P.read_model(a.model).expert_bytes()
    fit = json.loads(a.costs.read_text())
    c = Costs(rate=a.rate, latency=a.latency, **{f: fit[f] for f in ("upload", "drive", "begin")})
    gib = a.swap_gib
    today = Policy()
    arms = {
        "no member, no guesses": ("none", NO_GUESS),
        "no member, today's guesses": ("none", today),
        "1. today": ("misses", today),
        "   no guesses": ("misses", NO_GUESS),
        "4. the hottest on the member (by uses), today's guesses": ("uses", today),
        "4. the hottest 12 a layer left to the cards by name": ("not the top", today),
        "2. his tiers: hottest on the member, a guess slot, RAM, 2 and 3 ahead to a section": ("uses", Policy(guess_slot=True, swap_gib=gib, depths=(2, 3))),
        "2. the same, the guess in the cache's slots": ("uses", Policy(swap_gib=gib, depths=(2, 3))),
        "   today + the section (2 and 3 ahead)": ("misses", Policy(swap_gib=gib, depths=(2, 3))),
        "   today + the section (1 to 3 ahead)": ("misses", Policy(swap_gib=gib, depths=(1, 2, 3))),
        "3. arbiter, rig only": ("misses", Policy(arbiter=True)),
        "3. arbiter with the section": ("misses", Policy(arbiter=True, swap_gib=gib, depths=(1, 2, 3))),
    }  # fmt: skip
    with ProcessPoolExecutor(a.workers) as pool:
        tables = E.load_tables(pool, a.logs)
        texts = [n for n in tables if (a.logs / f"{n}.guesses").exists()]
        keys, jobs = [], []
        for n in texts:
            others = E.others_of(tables, n)
            for arm, (ranked, pol) in arms.items():
                held = None
                if ranked != "none":
                    one_score = {m: t["uses" if ranked == "uses" else "misses"] for m, t in tables.items()}  # fmt: skip
                    if ranked == "not the top":
                        uses = D.pooled({m: t["uses"] for m, t in tables.items()}, others, cost)  # fmt: skip
                        pooled = {b: v.copy() for b, v in uses.items()}
                        for b, v in pooled.items():
                            v[np.argsort(-uses[b])[: D.SLOTS]] = 0.0
                        held = P.choose(pooled, cost, D.BUDGET, "uneven")
                    else:
                        held = D.rank(one_score, others, cost, budget=D.BUDGET - int(pol.swap_gib * (1 << 30)))  # fmt: skip
                keys.append((n, arm))
                jobs.append((a.logs / f"{n}.routing", held, pol, c))
        got = dict(zip(keys, pool.map(one, jobs)))
    fields = ("loads", "ahead sent", "ahead right", "ram sent", "swap sent", "swap right", "static uses", "none", "member", "after", "stall")  # fmt: skip
    print("| policy | tok/s | against today | demand loads | saved | ahead: sent, right | to RAM | section: sent, right | member's experts | asks none | its turn, ms | waited for after the loads, ms | stall, ms |")  # fmt: skip
    print("|" + "---|" * 13)
    rows = []
    base = E.group_mean({n: got[(n, "no member, no guesses")]["loads"] for n in texts})
    ref = E.group_mean({n: got[(n, "1. today")]["ms"] for n in texts})
    for arm in arms:
        m = {f: E.group_mean({n: got[(n, arm)][f] for n in texts}) for f in (*fields, "ms")}  # fmt: skip
        rows.append({"policy": arm, **m, "texts": {n: got[(n, arm)] for n in texts}})
        print(f"| {arm} | {1000 / m['ms']:.2f} | {100 * (ref / m['ms'] - 1):+.1f} % | {m['loads']:.2f} | {100 * (1 - m['loads'] / base):.0f} % | {m['ahead sent']:.2f}, {m['ahead right']:.2f} | {m['ram sent']:.2f} | "
              f"{m['swap sent']:.2f}, {m['swap right']:.2f} | {m['static uses']:.2f} | {100 * m['none']:.1f} % | {m['member']:.2f} | {m['after']:.2f} | {m['stall']:.2f} |")  # fmt: skip
    a.out.write_text(json.dumps(rows, indent=1) + "\n")


LEADS = (1, 3, 8, 20, 69)


def foresee(job) -> dict:
    text, held, lead, accuracy, where, gib, costs, first, tokens = job
    ids, li, guesses, n_l = text if isinstance(text, tuple) else text_of(text)
    n = min(len(ids), first + tokens * n_l)
    ids, li, guesses = ids[:n], li[:n], guesses[:n]
    if where == "today":
        return run(ids, li, guesses, n_l, sets(held), Policy(), costs, first)
    if where == "no guesses":
        return run(ids, li, guesses, n_l, sets(held), NO_GUESS, costs, first)
    pol = Policy(lead=lead, to_links=where != "section", swap_gib=gib if where != "links" else 0.0)  # fmt: skip
    return run(ids, li, guesses, n_l, sets(held), pol, costs, first, known=predictor(ids, li, n_l, accuracy))  # fmt: skip


def cmd_oracle(a) -> None:
    """How much a predictor of experts could be worth: perfect, then at lower accuracies."""
    model = P.read_model(a.model)
    cost = model.expert_bytes()
    fit = json.loads(a.costs.read_text())
    c = Costs(rate=a.rate, latency=a.latency, **{f: fit[f] for f in ("upload", "drive", "begin")})  # fmt: skip
    ref = reference_text(model, a.log)
    gib = a.swap_gib
    keys, jobs = [], []
    with ProcessPoolExecutor(a.workers) as pool:
        tables = {n: t["misses"] for n, t in E.load_tables(pool, a.logs).items()}
        texts = [n for n in tables if (a.logs / f"{n}.guesses").exists() and n != "window_mineral"]  # fmt: skip
        old = D.held_of(a.placement)
        for n in [*texts, "reference"]:
            text = ref if n == "reference" else a.logs / f"{n}.routing"
            first = 88 * ref[3] if n == "reference" else 0
            others = E.others_of(tables, "window_mineral" if n == "reference" else n)
            held = D.rank(tables, others, cost)
            less = D.rank(tables, others, cost, budget=D.BUDGET - int(gib * (1 << 30)))
            arms = [("alone", None, 0, 0, "no guesses"), ("alone", None, 0, 0, "today"), ("split", held, 0, 0, "today")]  # fmt: skip
            if n in ("reference", "window_code"):
                arms.append(("split, the first window's placement", old, 0, 0, "today"))
            arms += [("alone", None, lead, 1.0, "links") for lead in LEADS]
            for lead in LEADS:
                for acc in (1.0, 0.9, 0.8, 0.74, 0.63, 0.56):
                    arms += [("split", held, lead, acc, "links"), ("split", less, lead, acc, "section"), ("split", less, lead, acc, "both")]  # fmt: skip
            for who, h, lead, acc, where in arms:
                keys.append((n, who, lead, acc, where))
                jobs.append((text, h, lead, acc, where, gib, c, first, a.tokens))
        got = dict(zip(keys, pool.map(foresee, jobs)))

    def ms(n, k):
        return got[(n, *k)]["ms"]

    def cells(k):
        mean = E.group_mean({n: ms(n, k) for n in texts})
        base = E.group_mean({n: ms(n, (k[0], 0, 0, "today")) for n in texts})
        return f"{1000 / ms('reference', k):.2f} | {1000 / mean:.2f} | {100 * (base / mean - 1):+.0f} %"  # fmt: skip

    print("| machine(s) | predictor | lead | accuracy | tok/s, reference | held out | against today |\n|---|---|---|---|---|---|---|")  # fmt: skip
    for k in dict.fromkeys(k[1:] for k in keys if k[1] in ("alone", "split")):
        print(f"| {k[0]} | {k[3]} | {k[1] or ''} | {k[2] or ''} | {cells(k)} |")
    print("\n| text | machine(s) | ms a token | the links idle | demand loads a token |\n|---|---|---|---|---|")  # fmt: skip
    for (n, who, lead, _, where), g in got.items():
        if n in ("reference", "window_code") and where == "today":
            print(f"| {n} | {who} | {g['ms']:.0f} | {g['links idle, ms a token']:.0f} | {69 * g['loads']:.0f} |")  # fmt: skip
    a.out.write_text(json.dumps([{"text": k[0], "who": k[1], "lead": k[2], "accuracy": k[3], "to": k[4], **g} for k, g in got.items()], indent=1) + "\n")  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    what = {"calibrate": cmd_calibrate, "policies": cmd_policies, "oracle": cmd_oracle, "moving": cmd_moving, "leaned": cmd_leaned}
    ap.add_argument("what", choices=what)
    ap.add_argument("--logs", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--log", type=Path)
    ap.add_argument("--placement", type=Path)
    ap.add_argument("--rate", type=float, default=350.0)
    ap.add_argument("--latency", type=float, default=3.0)
    ap.add_argument("--costs", type=Path, help="calibrate's file")
    ap.add_argument("--tokens", type=int, default=768, help="oracle: at most so many of a text")
    ap.add_argument("--swap-gib", type=float, default=6.0)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    what[a.what](a)


if __name__ == "__main__":
    main()
