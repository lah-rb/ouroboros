#!/usr/bin/env python3
"""Rung 1e: two ideas about what the member holds, scored offline on rung 1d's texts. Nothing here is built.

    rung1e.py offsets  --model GGUF --at DIR --out FILE       expert_read_bench's input, for a member that keeps the model in DIR
    rung1e.py router   --model GGUF --out FILE                routing_reader's --router file
    rung1e.py rank     --logs DIR --model GGUF --out F.json   idea 1: four scores to rank by, held out across texts, exact
    rung1e.py lean     --logs DIR --model GGUF --out F.json   idea 1 under the leans (the texts with .logits)
    rung1e.py shared   --logs DIR --out F.json                how much of one text's working set another text shares
    rung1e.py session  --logs DIR --model GGUF --rate R --out F.json        idea 2, the session's clock
    rung1e.py lookahead --logs DIR --model GGUF --log LOG --rate R --latency MS --out F.json   idea 2, the lookahead's clock

The four scores of an expert, each summed over a text's tokens: ``misses`` (card misses, today's), ``uses``, ``gate`` (the
router's weight of each use, as its share of the layer's), ``output`` (REAP's: the norm of what the use adds to the layer's
output, as its share of the layer's). Shares, because the raw norms grow from layer to layer and the budget is shared by all.
"""

from __future__ import annotations

import argparse
import json
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

import placement as P
import rung1d as D

SCORES = ("misses", "uses", "gate", "output")
EXPERT_BYTES = 20053977
#: perplexity change against the router weight lost: rung 1's curve, through the two leans that were measured
LEAN_POINTS = ((0.0176, 0.13), (0.0579, 1.61))


def weights(path: Path, log: P.RoutingLog) -> np.ndarray:
    """[gate, output][records, used]: each use's share of its layer visit."""
    raw = np.fromfile(path.with_suffix(".saliency"), np.float32)
    raw = raw.reshape(2, -1, len(log.layers), log.n_used)[:, -log.n_tokens :]
    raw = raw.reshape(2, -1, log.n_used).astype(np.float64)
    return raw / raw.sum(-1, keepdims=True)


def tables_of(path: Path) -> dict:
    """{score: {block: an expert's score a token}} of one text."""
    log = P.read_log(path)
    rep = P.simulate(log, D.SLOTS, tally=(0, log.n_tokens))
    w = weights(path, log)
    out = {"misses": {}, "uses": {}, "gate": {}, "output": {}}
    for i, b in enumerate(log.layers):
        rows = log.layer == b
        ids = log.ids[rows].ravel()
        out["misses"][b] = rep.misses[i] / log.n_tokens
        out["uses"][b] = rep.uses[i] / log.n_tokens
        for j, name in enumerate(("gate", "output")):
            out[name][b] = np.bincount(ids, w[j][rows].ravel(), log.n_expert) / log.n_tokens  # fmt: skip
    return out


def member_mask(log: P.RoutingLog, held: dict) -> np.ndarray:
    m = np.zeros((max(log.layers) + 1, log.n_expert), bool)
    for b, ids in held.items():
        m[b, ids] = True
    return m[log.layer[:, None], log.ids]


def score_all(job) -> dict:
    path, held = job
    log = P.read_log(path)
    m, w = member_mask(log, held), weights(path, log)
    return {
        **D.score(job),
        "uses held": float(m.mean()),
        "gate held": float((w[0] * m).sum(-1).mean()),
        "output held": float((w[1] * m).sum(-1).mean()),
    }


def load_tables(pool, logs: Path) -> dict:
    names = [n for n in D.available(logs)]
    return dict(zip(names, pool.map(tables_of, [logs / f"{n}.routing" for n in names])))


def others_of(tables: dict, name: str) -> list:
    return [m for m in tables if m not in D.TESTS and D.GROUPS[m] != D.GROUPS[name]]


def group_mean(rows: dict) -> float:
    """rows: {text: value}; every group the same."""
    g: dict = {}
    for n, v in rows.items():
        g.setdefault(D.GROUPS[n], []).append(v)
    return float(np.mean([np.mean(v) for v in g.values()]))


def cmd_offsets(a) -> None:
    lines = []
    for block, ts in P.read_model(a.model).expert_tensors().items():
        for e in range(ts[0].dims[-1]):
            part = []
            for t in ts:
                n = t.n_bytes // t.dims[-1]
                part.append(f"{a.at}/{t.part.name} {t.offset + e * n} {n}")
            lines.append(" ".join(part))
    a.out.write_text("\n".join(lines) + "\n")
    print(f"{len(lines)} experts")


def cmd_router(a) -> None:
    """routing_reader's --router file: what its lookahead needs of every layer's router."""
    model = P.read_model(a.model)
    blocks = sorted(model.expert_bytes())
    router = P.read_router(model, blocks)
    with a.out.open("wb") as f:
        np.array([len(blocks), model.n_expert, model.n_embd, *blocks], np.int32).tofile(f)
        for b in blocks:
            norm = P.read_matrix(model, f"blk.{b}.ffn_norm.weight")
            norm.tofile(f)
            np.asarray(router.bias.get(b, np.zeros(model.n_expert)), np.float32).tofile(f)
            (router.gate[b] * norm).astype(np.float32).tofile(f)


def cmd_rank(a) -> None:
    cost = P.read_model(a.model).expert_bytes()
    with ProcessPoolExecutor(a.workers) as pool:
        tables = load_tables(pool, a.logs)
        jobs, keys = [], []
        for n in tables:
            path = a.logs / f"{n}.routing"
            for s in SCORES:
                one = {m: t[s] for m, t in tables.items()}
                for arm, names in (("held out", others_of(tables, n)), ("own", [n])):
                    jobs.append((path, D.rank(one, names, cost)))
                    keys.append((n, s, arm))
            keys.append((n, "none", "alone"))
            jobs.append((path, {}))
        got = dict(zip(keys, pool.map(score_all, jobs)))
    out: dict = {"texts": {}, "means": {}}
    for (n, s, arm), g in got.items():
        g["saved"] = 1 - g["loads"] / got[(n, "none", "alone")]["loads"]
        out["texts"].setdefault(n, {})[f"{s}, {arm}"] = g
    print("| ranked by | texts | loads saved | tok/s | uses held | gate weight held | output held |\n|---|---|---|---|---|---|---|")  # fmt: skip
    for arm in ("held out", "own"):
        for s in SCORES:
            m = {f: group_mean({n: got[(n, s, arm)][f] for n in tables}) for f in ("saved", "tok/s", "uses held", "gate held", "output held")}  # fmt: skip
            out["means"][f"{s}, {arm}"] = m
            print(f"| {s} | {arm} | {100 * m['saved']:.1f} % | {m['tok/s']:.2f} | {100 * m['uses held']:.1f} % | {100 * m['gate held']:.1f} % | {100 * m['output held']:.1f} % |")  # fmt: skip
    a.out.write_text(json.dumps(out, indent=1) + "\n")


def perplexity(lost: float) -> float:
    (x0, y0), (x1, y1) = LEAN_POINTS
    power = np.log(y1 / y0) / np.log(x1 / x0)
    return float(y0 * (max(lost, 0.0) / x0) ** power)


_ROUTER = None


def lean_one(model: Path, job) -> dict:
    global _ROUTER
    path, held, lean, favour, slots = job
    log = P.read_log(path)
    if _ROUTER is None:
        _ROUTER = P.read_router(P.read_model(model), log.layers)
    logits = np.memmap(path.with_suffix(".logits"), np.float16, "r").reshape(-1, log.n_expert)[-len(log.layer) :]  # fmt: skip
    rep = P.simulate(
        log, slots, remote=held, ram_slots=D.RAM_SLOTS, lean=lean, favour_remote=favour,
        logits=logits.astype(np.float32), router=_ROUTER,
    )  # fmt: skip
    kept = float(rep.kept.sum() / rep.own.sum())
    return {
        "kept": kept, "perplexity %": perplexity(1 - kept), "loads a visit": float(rep.loads.mean()),
        "tok/s": 1000 / D.token_ms(rep, len(log.layers), bool(held)),
    }  # fmt: skip


def cmd_lean(a) -> None:
    cost = P.read_model(a.model).expert_bytes()
    with ProcessPoolExecutor(a.workers) as pool:
        tables = load_tables(pool, a.logs)
        texts = [n for n in tables if (a.logs / f"{n}.logits").exists()]
        jobs, keys = [], []
        for n in texts:
            for slots in (12, 17):
                for lean in (0.5, 1.0):
                    keys.append((n, slots, lean, "alone", False))
                    jobs.append((a.logs / f"{n}.routing", {}, lean, False, slots))
                    for s in SCORES:
                        held = D.rank({m: t[s] for m, t in tables.items()}, others_of(tables, n), cost)  # fmt: skip
                        for favour in (True, False):
                            keys.append((n, slots, lean, s, favour))
                            jobs.append((a.logs / f"{n}.routing", held, lean, favour, slots))  # fmt: skip
        got = list(pool.map(partial(lean_one, a.model), jobs))
    rows = [{"text": k[0], "slots": k[1], "lean": k[2], "ranked by": k[3], "favoured": k[4], **g} for k, g in zip(keys, got)]  # fmt: skip
    a.out.write_text(json.dumps(rows, indent=1) + "\n")
    print("| slots | lean | the member | weight kept, by text | perplexity by rung 1's curve | tok/s |\n|---|---|---|---|---|---|")  # fmt: skip
    for key in dict.fromkeys(k[1:] for k in keys):
        rs = [r for r in rows if (r["slots"], r["lean"], r["ranked by"], r["favoured"]) == key]  # fmt: skip
        who = key[2] if key[2] == "alone" else f"by {key[2]}, {'favoured' if key[3] else 'not favoured'}"  # fmt: skip
        kept = ", ".join(f"{100 * r['kept']:.2f}" for r in rs)
        print(f"| {key[0]} | {key[1]} | {who} | {kept} | +{np.mean([r['perplexity %'] for r in rs]):.2f} % | {np.mean([r['tok/s'] for r in rs]):.2f} |")  # fmt: skip


def top_set(counts: np.ndarray, n: int) -> set:
    flat = counts.ravel()
    order = np.argsort(-flat, kind="stable")[:n]
    return set(order[flat[order] > 0].tolist())


def missed(path: Path, whole: bool = False) -> tuple:
    """(log, [records, used] bool): which uses miss the card slots without a member."""
    log = P.read_routing(path, whole)
    return log, P.simulate(log, D.SLOTS, keep_loaded=True).loaded


def window_counts(path: Path, tokens: int) -> list:
    """The card misses of each stretch of ``tokens`` tokens: [stretch][layer, expert]."""
    log, miss = missed(path)
    li = np.searchsorted(log.layers, log.layer)
    out = []
    for t in range(0, log.n_tokens - tokens + 1, tokens):
        rows = (log.token >= t) & (log.token < t + tokens)
        key = (li[rows][:, None] * log.n_expert + log.ids[rows])[miss[rows]]
        out.append(np.bincount(key, minlength=len(log.layers) * log.n_expert))
    return out


def cmd_shared(a) -> None:
    names = [n for n in D.available(a.logs)]
    held = D.BUDGET // EXPERT_BYTES
    with ProcessPoolExecutor(a.workers) as pool:
        wins = dict(zip(names, pool.map(partial(window_counts, tokens=256), [a.logs / f"{n}.routing" for n in names])))  # fmt: skip
    wins = {n: w for n, w in wins.items() if len(w) >= 4}
    out: dict = {}
    print("| text | share of a 256-token stretch's misses that the best set of the stretch before covers | 2 before | 4 before | 8 before | its own best set | another text's |")  # fmt: skip
    print("|---|---|---|---|---|---|---|")
    for n, w in wins.items():
        sets = [top_set(c, held) for c in w]

        def cover(s, c):
            return float(c[list(s)].sum() / c.sum())

        by = {d: float(np.mean([cover(sets[i - d], w[i]) for i in range(d, len(w))])) for d in (1, 2, 4, 8) if len(w) > d}  # fmt: skip
        own = float(np.mean([cover(s, c) for s, c in zip(sets, w)]))
        far = float(np.mean([cover(top_set(v[0], held), c) for m, v in wins.items() if D.GROUPS[m] != D.GROUPS[n] for c in w[:4]]))  # fmt: skip
        out[n] = {"before": by, "own": own, "another text": far}
        print(f"| {n} | " + " | ".join(f"{100 * by[d]:.0f} %" if d in by else "" for d in (1, 2, 4, 8)) + f" | {100 * own:.0f} % | {100 * far:.0f} % |")  # fmt: skip
    a.out.write_text(json.dumps(out, indent=1) + "\n")


class Session:
    """The member's set follows the running text. The rig ranks: a pool-wide score of prior x the across-texts table (in
    tokens' worth of misses) + the text's own card misses (what would miss with no member, halved every ``half``
    tokens). Every ``every`` tokens it names the swaps, the best not held against the worst held, as many as the drive
    can read in the time the stretch took; they are in force one stretch later, by token count."""

    def __init__(self, log, miss, first, start, prior, prior_tokens, half, every, rate):
        self.log, self.miss, self.first = log, miss, first
        self.prior = prior_tokens * prior
        self.half, self.every, self.rate = half, every, rate
        self.n_l, self.n_e = prior.shape
        self.held = start.copy()  # [layer, expert] bool
        self.counts = np.zeros(prior.size)
        self.waiting: list = []
        self.ms, self.mark, self.swaps = 0.0, 0.0, 0
        self.moves: dict = {}  # token -> the swaps in force from it
        self.li = np.searchsorted(log.layers, log.layer)

    def see(self, t0: int, t1: int) -> None:
        rows = slice(t0 * self.n_l, t1 * self.n_l)
        key = (self.li[rows][:, None] * self.n_e + self.log.ids[rows])[self.miss[rows]]
        self.counts = self.counts * 0.5 ** ((t1 - t0) / self.half) + np.bincount(key, minlength=self.counts.size)  # fmt: skip

    def pick(self, most: int) -> list:
        score = self.prior.ravel() + self.counts
        held = self.held.ravel()
        out_ids, in_ids = np.flatnonzero(held), np.flatnonzero(~held)
        k = min(most, len(out_ids), len(in_ids))
        if k <= 0:
            return []
        worst = out_ids[np.argsort(score[out_ids], kind="stable")[:k]]
        best = in_ids[np.argsort(-score[in_ids], kind="stable")[:k]]
        keep = score[best] > score[worst] + 1.0  # a swap has to win by a miss
        return list(zip(best[keep].tolist(), worst[keep].tolist()))

    def apply(self, swaps: list, held: list) -> None:
        for new, old in swaps:
            self.held.ravel()[new], self.held.ravel()[old] = True, False
            held[new // self.n_e].add(new % self.n_e)
            held[old // self.n_e].discard(old % self.n_e)
        self.swaps += len(swaps)

    def __call__(self, r: int, li: int, state) -> None:
        if r:
            self.ms += D.WINDOW["t0_ms"] / self.n_l + float(D.layer_ms(state.loads[r - 1], state.remote[r - 1]))  # fmt: skip
        t = r // self.n_l
        if li or t == 0 or t % self.every:
            return
        self.apply(self.waiting, state.held)
        self.moves[t] = self.waiting
        self.see(self.first + t - self.every, self.first + t)
        self.waiting = self.pick(int(self.rate * (self.ms - self.mark) / 1000))
        self.mark = self.ms


def table_matrix(counts: dict) -> np.ndarray:
    return np.array([counts[b] for b in sorted(counts)])


def held_matrix(held: dict, shape) -> np.ndarray:
    m = np.zeros(shape, bool)
    for i, b in enumerate(sorted(held)):
        m[i, held[b]] = True
    return m


def session_one(job) -> dict:
    path, start, prior, spec, rate = job
    log = P.read_routing(path)
    whole, miss = missed(path, whole=True)
    first = whole.n_tokens - log.n_tokens
    blocks = log.layers
    s = None
    if spec is not None:
        s = Session(whole, miss, first, held_matrix(start, prior.shape), prior, spec["prior"], spec["half"], spec["every"], rate)  # fmt: skip
        if spec["prompt"] and first:  # the prompt's own routing, seen while it was read, and time enough to load it all
            s.see(0, first)
            sets = [set() for _ in blocks]
            s.apply(s.pick(1 << 30), sets)
            start = {b: np.flatnonzero(s.held[i]) for i, b in enumerate(blocks)}
    rep = P.simulate(log, D.SLOTS, remote=start, ram_slots=D.RAM_SLOTS, move=s)
    n_l, bins = len(blocks), 128
    per = rep.remote.reshape(log.n_tokens, n_l).sum(1) / (n_l * log.n_used)
    half = log.n_tokens // 2 * n_l
    return {
        "tok/s": 1000 / D.token_ms(rep, n_l, True), "loads a visit": float(rep.loads.mean()), "share": float(per.mean()),
        "second half": {
            "share": float(per[log.n_tokens // 2 :].mean()),
            "tok/s": 1000 / (D.WINDOW["t0_ms"] + n_l * float(D.layer_ms(rep.loads[half:], rep.remote[half:]).mean())),
        },
        "share by 128 tokens": [float(per[i : i + bins].mean()) for i in range(0, log.n_tokens, bins)],
        "moves": s.moves if s else {}, "swaps a token": (s.swaps / log.n_tokens) if s else 0.0, "prompt": first,
    }  # fmt: skip


SPECS = {
    "every 32, half-life 512, prior 256": {"every": 32, "half": 512, "prior": 256, "prompt": False},
    "the same + the prompt": {"every": 32, "half": 512, "prior": 256, "prompt": True},
    "every 128": {"every": 128, "half": 512, "prior": 256, "prompt": True},
    "half-life 128": {"every": 32, "half": 128, "prior": 256, "prompt": True},
    "half-life 2048": {"every": 32, "half": 2048, "prior": 256, "prompt": True},
    "prior 64": {"every": 32, "half": 512, "prior": 64, "prompt": True},
    "prior 1024": {"every": 32, "half": 512, "prior": 1024, "prompt": True},
    "prior 64, half-life 2048": {"every": 32, "half": 2048, "prior": 64, "prompt": True},
    "prior 16, half-life 2048": {"every": 32, "half": 2048, "prior": 16, "prompt": True},
    "prior 64, no prompt": {"every": 32, "half": 512, "prior": 64, "prompt": False},
}  # fmt: skip


def cmd_session(a) -> None:
    cost = P.read_model(a.model).expert_bytes()
    with ProcessPoolExecutor(a.workers) as pool:
        tables = {n: t["misses"] for n, t in load_tables(pool, a.logs).items()}
        jobs, keys = [], []
        for n in tables:
            path, others = a.logs / f"{n}.routing", others_of(tables, n)
            groups = len({D.GROUPS[m] for m in others})
            prior = table_matrix(D.pooled(tables, others, cost)) / groups
            start = D.rank(tables, others, cost)
            arms = {"static, held out": (start, None), "static, its own": (D.rank(tables, [n], cost), None)}  # fmt: skip
            arms.update({k: (start, v) for k, v in SPECS.items()})
            for arm, (s, spec) in arms.items():
                keys.append((n, arm))
                jobs.append((path, s, prior, spec, a.rate))
        got = dict(zip(keys, pool.map(session_one, jobs)))
    arms = list(dict.fromkeys(k[1] for k in keys))
    print("| the member's set | uses held | second half | tok/s | second half | swaps a token |\n|---|---|---|---|---|---|")  # fmt: skip
    for arm in arms:
        m = {f: group_mean({n: got[(n, arm)][f] for n in tables}) for f in ("share", "tok/s", "swaps a token")}  # fmt: skip
        h = {f: group_mean({n: got[(n, arm)]["second half"][f] for n in tables}) for f in ("share", "tok/s")}  # fmt: skip
        print(f"| {arm} | {100 * m['share']:.1f} % | {100 * h['share']:.1f} % | {m['tok/s']:.2f} | {h['tok/s']:.2f} | {m['swaps a token']:.1f} |")  # fmt: skip
    a.out.write_text(json.dumps([{"text": k[0], "arm": k[1], **{f: v for f, v in g.items() if f != "moves"}} for k, g in got.items()], indent=1) + "\n")  # fmt: skip


def deep_guesses(model, log: P.RoutingLog, depths) -> dict:
    """{depth: [records, 8]}: record r's layer guessed from the router's input ``depth`` layers before it (the lookahead's way:
    that input, rescaled by this layer's norm, through this layer's router), best first; -1 where there is none."""
    router = P.read_router(model, log.layers)
    norm = {b: P.read_matrix(model, f"blk.{b}.ffn_norm.weight") for b in log.layers}
    out = {d: np.full((len(log.layer), 8), -1, np.int32) for d in depths}
    for b in log.layers:
        rows = np.flatnonzero(log.layer == b)
        h = log.x(rows) / norm[b]
        h /= np.sqrt((h * h).mean(1, keepdims=True))
        for d in depths:
            c = b + d
            if c not in router.gate:
                continue
            sel = router.probs((h * norm[c]) @ router.gate[c].T) + router.bias.get(c, 0.0)
            out[d][rows + d] = np.argsort(-sel, axis=1, kind="stable")[:, :8]
    return out


class Lookahead:
    """The member reads guesses off its drive into swap slots. At a layer the rig sends its best ``take`` guesses of the layer
    ``depth`` further on that nobody holds; the drive reads ``rate`` experts a second, none sooner than ``latency`` ms, and a
    guess that could not arrive before its layer's turn at the current pace is not sent. What has arrived stays until the swap
    slots are full (least recently used out)."""

    def __init__(self, guess, ids, depth, take, room, rate, latency):
        self.guess, self.ids, self.depth, self.take, self.room = guess, ids, depth, take, room
        self.service, self.latency = 1000 / rate, latency
        self.now = self.free = 0.0
        self.pace = 2.4
        self.swap: OrderedDict = OrderedDict()  # (layer, expert) -> arrival, ms
        self.sent = self.in_time = self.right = self.used = 0

    def __call__(self, r: int, li: int, state) -> None:
        n_l = len(state.held)
        if r:
            ms = D.WINDOW["t0_ms"] / n_l + float(D.layer_ms(state.loads[r - 1], state.remote[r - 1]))  # fmt: skip
            self.now += ms
            self.pace += 0.02 * (ms - self.pace)
        ids = self.ids[r]
        for e in ids:
            key = (li, e)
            if key in self.swap and self.swap[key] <= self.now:
                state.held[li].add(e)
                self.swap.move_to_end(key)
                self.used += 1
        to = li + self.depth
        if to >= n_l:
            return
        sent = 0
        for e in self.guess[r + self.depth].tolist() if r + self.depth < len(self.ids) else ():  # fmt: skip
            if sent == self.take:
                break
            if e in state.held[to] or (to, e) in self.swap or e in state.slot_of[to]:
                continue
            begin = max(self.now, self.free)
            arrive = max(begin + self.service, begin + self.latency)
            if arrive > self.now + self.depth * self.pace:
                break
            self.free = begin + self.service
            while len(self.swap) >= self.room:
                (ol, oe), _ = self.swap.popitem(last=False)
                state.held[ol].discard(oe)
            self.swap[(to, e)] = arrive
            sent += 1
            self.sent += 1
            self.right += e in self.ids[r + self.depth]


def cmd_lookahead(a) -> None:
    model = P.read_model(a.model)
    cost = model.expert_bytes()
    log = P.read_log(a.log)
    with ProcessPoolExecutor(a.workers) as pool:
        tables = {n: t["misses"] for n, t in load_tables(pool, a.logs).items()}
    others = others_of(tables, "window_mineral")
    guesses = deep_guesses(model, log, (1, 2, 3))
    out: dict = {"accuracy": {}, "arms": []}
    for d, g in guesses.items():
        ok = g[:, 0] >= 0
        hit = (g[ok][:, :, None] == log.ids[ok][:, None, :]).any(2)
        out["accuracy"][d] = {"of the eight": float(hit.mean()), "by rank": hit.mean(0).tolist()}  # fmt: skip
        print(f"{d} ahead: {100 * hit.mean():.0f} % of the eight; by rank " + " ".join(f"{100 * v:.0f}" for v in hit.mean(0)))  # fmt: skip
    ids = log.ids.tolist()
    n_l = len(log.layers)

    def run(what, held, look):
        rep = P.simulate(log, D.SLOTS, remote=held, ram_slots=D.RAM_SLOTS, move=look)
        row = {"arm": what, "loads a visit": float(rep.loads.mean()), "share": float(rep.remote.mean() / log.n_used),
               "tok/s": 1000 / D.token_ms(rep, n_l, bool(held))}  # fmt: skip
        if look:
            row.update({"sent a token": look.sent / log.n_tokens, "right": look.right / max(1, look.sent), "used a token": look.used / log.n_tokens})  # fmt: skip
        out["arms"].append(row)
        extra = f"{row['sent a token']:.1f} | {100 * row['right']:.0f} % | {row['used a token']:.1f}" if look else " | | "  # fmt: skip
        print(f"| {what} | {row['loads a visit']:.3f} | {100 * row['share']:.1f} % | {row['tok/s']:.2f} | {extra} |")  # fmt: skip
        return row

    print("| the member | loads a visit | uses held | tok/s | reads sent a token | right | uses served from swap a token |\n|---|---|---|---|---|---|---|")  # fmt: skip
    run("none", {}, None)
    run("static, held out", D.rank(tables, others, cost), None)
    for gib in (2, 6, 12):
        held = D.rank(tables, others, cost, budget=D.BUDGET - (gib << 30))
        run(f"static, {gib} GiB less", held, None)
        for d in (1, 2, 3):
            for take in (1, 3):
                look = Lookahead(guesses[d], ids, d, take, (gib << 30) // EXPERT_BYTES, a.rate, a.latency)  # fmt: skip
                run(f"{gib} GiB swap, {d} ahead, up to {take} a layer", held, look)
    a.out.write_text(json.dumps(out, indent=1) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    what = {"offsets": cmd_offsets, "router": cmd_router, "rank": cmd_rank, "lean": cmd_lean, "shared": cmd_shared, "session": cmd_session, "lookahead": cmd_lookahead}  # fmt: skip
    ap.add_argument("what", choices=what)
    ap.add_argument("--logs", type=Path)
    ap.add_argument("--model", type=Path)
    ap.add_argument("--log", type=Path)
    ap.add_argument("--at", default="")
    ap.add_argument("--rate", type=float, default=350.0)
    ap.add_argument("--latency", type=float, default=3.0)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    what[a.what](a)


if __name__ == "__main__":
    main()
