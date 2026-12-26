#!/usr/bin/env python3
"""The routing lean changed on a loaded model, on the cards: what the CPU tests cannot show (2026-12-25).

    steps    one load, one forced text, a lean an arm: --leans 0,0.5,0,1,0,2,4,8,16,resident,0 by default. Every arm starts from the same
             prompt. Read: the arms at 0 bit for bit the first one's; loads a token against the lean, down to resident only; tok/s; each
             arm's distance from the exact one; the cards' memory before and after every change.
    span     a session that spans leans: exact and leaned tokens over an exact past and over a leaned one, at a few hundred positions of a
             recorded text (the question of the operator, 2026-12-25: "If it does not harm the session (which I suspect it would not) then
             I would allow it").
    verdict  the rule below on a finished span. No card.

    cd llmvp && .venv/bin/python ../dev/moe_stream/runtime_lean/lean_cards.py steps --config C --bundle B --ids ids.json --out steps.json
    ... span --config C --bundle B --ids ids.json --out span.json;  verdict span.json
    ... --model M.gguf --bundle PATH --slots S --text FILE     the same on the CPU, for a rehearsal (cards hidden)

No server: the model is loaded as LLMVP loads it (the backend's own options and environment; a split config asks its member first), at lean 0,
and every lean is set by ouro_moe_stream_set_lean. A split runs with its member's set FIXED, so that forks start alike. Overrides are printed.

THE SPAN. Two sequences hold the same text: E read exact in micro-batches, L as a session at the lean writes it (its prompt in micro-batches,
then ONE TOKEN A PASS at the lean). At every probed position p, on forks of the two that hold what precedes p:
    EE  an exact token over the exact past: THE REFERENCE        EL  an exact token over the leaned past: a session stepping back to 0
    LL  a leaned token over the leaned past: staying at the lean  LE  a leaned token over the exact past: a session stepping up
  and two floors: EE' the exact read's own logits at p (the same model by another route: reordered arithmetic), and LL' the leaned session's own
  logits at p (LL again from other slots: a leaned token is one draw of what happened to be loaded). A leaned fork starts --warm tokens earlier,
  one at a time at the lean, as read_conditions.py's do and for its reason. The two pasts are read up to a fork's start and forked there, at their head, so that
  a sliding-window cache still holds the fork's window (2026-12-26: read a block ahead, MiMo's forks lost theirs once its cache had gone round).

THE RULE FOR "DOES NOT HARM" (written before any reading on the cards; do not change it after one). D(x) = KL(EE || x) at a position, exact;
the OPEN positions are those where EE gives its top token under 0.99. A ratio is of two conditions' medians over the open positions, with a
95 % interval from 4,000 paired bootstrap draws of blocks of 8 neighbouring positions. The 90th percentile's ratio is read beside it.
  A  STEPPING BACK (EL). Whoever steps back to 0 could have stayed at the lean (LL). Not harmed: EL is no farther from the reference than LL,
     the ratio D(EL)/D(LL) with its whole interval at most 1.1, at the median and at the 90th percentile.
  B  STEPPING UP (LE). Not harmed by its past being exact: D(LE)/D(LL) likewise at most 1.1.
  C  THE WRITTEN TEXT. The mean log-probability of the tokens really written falls from EE to EL by no more than it does from EE to LL plus
     0.02 nats, by the upper end of the interval of the difference; LE likewise. (What a lean of 1 costs by itself, README step 27. It takes some
     700 positions to tell 0.02 from nothing, hence --every 8.)
  D  NO SURPRISE OF ITS OWN. Positions where EL (or LE) gives the written token under a hundredth of what BOTH EE and LL give it: at most 1 in 200.
  E  NO GROWTH. The median of D(EL) over the last third of the leaned tokens is at most 1.5 times that over the first third, or its interval
     reaches below 1.5.
  DOES NOT HARM: A to E all hold. HARMS: A or B fails with its whole interval above 1.1, or D fails. Anything else: CANNOT SAY (read more).
  Said beside it, not part of it: whether stepping back is worth it, D(EL) against D(LL); and whether D(EL) is at the floor, D(EE').
Limits. The text was written at a lean of 1, so its words favour the leaned conditions. A turn is not generated: what a mixed session would
have become is not measured, only its next-token odds. E reaches as far as --leaned tokens, not to a session of a hundred thousand.
A rehearsal on OLMoE (CPU, 24 slots of 64 experts, a lean of 1, 150 positions, 2026-12-25) said CANNOT SAY, for want of positions, and showed what
to look for: most of the lean's distance sat in the PAST and not in the token. An exact token over the leaned past kept 85 % of it, a leaned token
over the exact past 28 %."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

LLMVP = Path(__file__).resolve().parents[3] / "llmvp"
CLOSE, FALL, SURPRISE, GROWTH, P_OPEN, BLOCK, DRAWS = 1.1, 0.02, 1 / 200, 1.5, 0.99, 8, 4000


# ---- the model ----------------------------------------------------------------------------------------------------------------------


def config_of(name: str):
    """A config by its name in the catalog, or a file's own path (a rehearsal's)."""
    from core import config as C

    return C.load_config(Path(name)) if name.endswith(".yaml") else C.load_named_config(name)


class Loaded:
    """The streamed model at lean 0, a context of three sequences or more, and the text."""

    def __init__(self, a, n_ctx: int | None):
        self.backend = self.inst = None
        if a.model:
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
            import ouro_llama as om

            om.load(a.bundle)
            from inference.load_options import context_options, model_options

            os.environ |= {"LLAMA_MOE_STREAM_READ_CHUNK_KB": "1024", "LLAMA_MOE_STREAM_READ_THREADS": "2", "LLAMA_MOE_STREAM_RAM_CACHE_GB": "0.5",
                           "LLAMA_MOE_STREAM_PREFETCH": "2", "LLAMA_MOE_STREAM_UPLOAD_AHEAD": "1"}  # fmt: skip
            self.n_batch = 64
            mo = model_options({"n_gpu_layers": 0, "split_mode": "none", "moe_stream": True, "moe_stream_slots": a.slots, "moe_stream_io_threads": 2})
            co = context_options({"n_ctx": n_ctx or 4096, "n_batch": 64, "n_ubatch": 64, "flash_attn_type": "auto", "kv_unified": True}, n_seq_max=4, n_threads=4)
            co["n_threads_batch"] = 4
            self.model = om.Model(a.model, mo)
            self.ctx = om.Context(self.model, co)
        else:
            from core import config as C
            from inference.attention_record import Asker
            from inference.backends import llama_cpp_backend as B

            cfg = config_of(a.config)
            over = {"moe_stream_lean": None, "moe_stream_lean_max": float("inf"), "ouro_bundle": a.bundle or cfg.model.ouro_bundle}
            over |= {"moe_stream_split_follow": False} if cfg.model.moe_stream_split else {}
            over |= {"n_ctx": n_ctx} if n_ctx else {}
            over |= {"moe_stream_slots": a.slots} if a.slots else {}
            over |= getattr(a, "over", None) or {}  # another script's own (kimi_shape/rehearsal_cards.py)
            for k, v in over.items():
                print(f"override (in memory): model.{k}: {getattr(cfg.model, k)} -> {v}")
            cfg = cfg.model_copy(update={"model": cfg.model.model_copy(update=over)})
            C.set_config(cfg)
            self.n_batch = cfg.model.n_batch
            self.backend = B.LlamaCppBackend(cfg, primary=True, asker=Asker.GATE)  # it measures: an unproven attention is a line in the log
            if getattr(a, "outputs", 0):  # a decode that asks logits of more rows than the context was made for aborts
                self.backend._outputs_a_decode = lambda: a.outputs
            self.backend._kv_preflight()
            B._install_ggml_log_forwarding()
            self.inst = self.backend._create_primary_instance()
            self.model, self.ctx = self.inst._model, self.inst._ctx
            from inference.llama_compat import ouro_module

            om = ouro_module()
        self.om, self.lean = om, 0.0
        self.split = bool(self.backend and self.backend.config.model.moe_stream_split)
        if a.text:
            self.ids = list(self.model.tokenize(Path(a.text).read_bytes(), add_special=True, parse_special=False))
            self.n_prompt = min(len(self.ids) // 3, 256)
        else:
            doc = json.load(open(a.ids))
            self.ids, self.n_prompt = doc["ids"], int(doc["n_prompt"])
        self.n_seq = 4
        self.window = next((int(v) for k, v in self.model.metadata().items() if k.endswith(".attention.sliding_window")), 0)

    def close(self) -> None:
        if self.inst is not None:
            self.inst.close()
        else:
            self.ctx.close()
            self.model.close()

    def set(self, lean: float) -> None:
        self.model.moe_stream_set_lean(lean)
        self.lean = lean

    def loads(self) -> dict:
        c = self.model.moe_stream_counters()
        return {"loads": c["misses"] - c["ahead_used"] + c["ahead"] + c["preloads"], "drive": c["ram_loads"] - c["ram_hits"] + c["reads"]}

    def feed(self, seq: int, start: int, end: int, one_by_one: bool = False, keep=()) -> dict:
        """Tokens [start, end) of the text onto seq; the logits after the positions of ``keep``."""
        out, step = {}, 1 if one_by_one else self.n_batch
        for lo in range(start, end, step):
            hi = min(end, lo + step)
            b = self.om.Batch(hi - lo, 0, self.n_seq)
            for p in range(lo, hi):
                b.add_token(int(self.ids[p]), p, [seq], p in keep or p + 1 == hi)
            rc = self.ctx.decode(b)
            b.close()
            if rc != 0:
                raise RuntimeError(f"decode [{lo}, {hi}) on sequence {seq} returned {rc}")
            for p in keep:
                if lo <= p < hi:
                    out[p] = np.array(self.ctx.logits_ith(p - lo))
        return out

    def fork(self, src: int, dst: int, end: int) -> None:
        self.ctx.memory_seq_rm(dst, -1, -1)
        self.ctx.memory_seq_cp(src, dst, 0, end)
        first, last = self.ctx.memory_seq_pos_min(dst), self.ctx.memory_seq_pos_max(dst)
        # What the token at ``end`` can see through a standard sliding window (llama-hparams.h, is_masked_swa: a key p0 is masked for a
        # query p1 when p1 - p0 >= n_swa): the keys from end - window + 1 on. Until 2026-12-26 this asked for one position more, the one at
        # end - window, which the model never reads and the cache does not keep: a fork taken at its past's head holds exactly the rest.
        need = max(0, end - self.window + 1) if self.window else 0
        if last != end - 1 or first > need:
            raise RuntimeError(f"the fork at {end} holds positions {first} to {last} and its first token sees from {need}: the window's cells are gone")


def cards_mib() -> list:
    """This process's own share of each card (a desktop's or another job's is not it)."""
    got = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,gpu_bus_id,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True)
    mine = [ln.split(", ") for ln in got.stdout.splitlines()] if got.returncode == 0 else []
    return [int(m[2]) for m in sorted(mine, key=lambda m: m[1]) if int(m[0]) == os.getpid()]


def logp(x) -> np.ndarray:
    x = np.asarray(x, np.float64)
    m = x.max()
    return x - m - np.log(np.exp(x - m).sum())


def kl(a, b) -> float:
    return max(0.0, float((np.exp(a) * (a - b)).sum()))


# ---- steps --------------------------------------------------------------------------------------------------------------------------


def steps(a) -> int:
    from core.routing_lean import lean_word, parse_lean

    leans = [parse_lean(w if w == "resident" else float(w)) for w in a.leans.split(",")]
    if leans[0] != 0:
        raise SystemExit("the first arm is the reference: 0")
    m = Loaded(a, a.n_ctx)
    n0, n = min(m.n_prompt, a.prompt), a.tokens
    base, arms = None, []
    m.feed(0, 0, n0)
    print(f"{n0} tokens of prompt, {n} forced a pass an arm; memory of this process {cards_mib()} MiB", flush=True)
    for lean in leans:
        before = cards_mib()
        m.set(lean)
        m.fork(0, 1, n0)
        rows, t, c0, first = [], [], m.loads(), None
        for p in range(n0, n0 + n):
            t0 = time.time()
            rows.append(m.feed(1, p, p + 1, True, (p,))[p])
            t.append(time.time() - t0)
            first = first or cards_mib()
            if p == n0 + a.skip - 1:
                c0 = m.loads()
        c1 = m.loads()
        lps = [logp(r) for r in rows]
        base = base or (rows, lps)
        arm = {
            "lean": lean_word(lean),
            "sha256": hashlib.sha256(b"".join(r.tobytes() for r in rows)).hexdigest(),
            "tok_s": round((n - a.skip) / sum(t[a.skip :]), 3),
            **{k + "_a_token": round((c1[k] - c0[k]) / (n - a.skip), 3) for k in c1},
            "kl_exact_median": float(np.median([kl(x, y) for x, y in zip(base[1], lps)])),
            "same_first_choice": float(np.mean([x.argmax() == y.argmax() for x, y in zip(base[0], rows)])),
            "nats_written": float(np.mean([y[m.ids[p + 1]] - x[m.ids[p + 1]] for p, (x, y) in enumerate(zip(base[1], lps), n0)])),
            "mib_before": before, "mib_after_first_token": first,
        }  # fmt: skip
        arms.append(arm)
        print(json.dumps(arm), flush=True)
    exact = [x for x in arms if x["lean"] == 0]
    resident = [x for x in arms if x["lean"] == "resident"]
    checks = {
        "every arm at 0 is the first one's, bit for bit": len({x["sha256"] for x in exact}) == 1,
        "a lean moves the logits": all(x["sha256"] != arms[0]["sha256"] for x in arms if x["lean"] != 0),
        "resident only loads nothing": all(x["loads_a_token"] == 0 and x["drive_a_token"] == 0 for x in resident),
    }
    Path(a.out).write_text(json.dumps({"config": a.config or a.model, "split": m.split, "prompt": n0, "tokens": n, "skip": a.skip, "arms": arms, "checks": checks}, indent=1))
    m.close()
    for what, ok in checks.items():
        print(f"[{'ok' if ok else 'FAILED'}] {what}")
    return 0 if all(checks.values()) else 1


# ---- span ---------------------------------------------------------------------------------------------------------------------------

KINDS = ("EE", "EL", "LL", "LE", "EE'", "LL'")


def span(a) -> int:
    n0 = None
    m = Loaded(a, a.n_ctx)
    n0 = m.n_prompt if not a.prompt else min(a.prompt, m.n_prompt)
    end = min(len(m.ids) - 1, n0 + a.leaned)
    probes = list(range(n0 + a.every - 1, end, a.every))
    n_vocab = m.model.n_vocab() if callable(m.model.n_vocab) else m.model.n_vocab
    if m.ctx.n_ctx() < 2 * end + 64:
        raise SystemExit(f"two pasts of {end} tokens and the forks do not fit a window of {m.ctx.n_ctx()}: --n-ctx, --leaned")
    print(f"prompt {n0}, {end - n0} tokens at a lean of {a.lean:g} one a pass, {len(probes)} positions, {2 + 2 * (a.warm + 1)} fork decodes each", flush=True)
    E, L, F = 0, 1, 2
    m.set(0.0)
    m.feed(E, 0, n0)
    m.set(a.lean)
    m.feed(L, 0, n0)
    # Every fork is taken AT ITS PAST'S HEAD (2026-12-26). A sliding-window cache gives a sequence's cells away once they are behind its
    # window (llama-kv-cache.cpp, find_slot: a cell masked for its own sequence is free), so a fork taken behind the head lost its window
    # as soon as the cache had gone round: on MiMo, whose window is 128, the fork at 11,734 held 7 positions after 1,280 leaned tokens,
    # where the pasts had been read a block of 256 ahead and forked afterwards. Now the two pasts are read up to a fork's start, forked,
    # and read on: the exact past in pieces of at most --every tokens, the leaned one a token a pass as before.
    rows, t0, head, saved, doc = [], time.time(), n0, n0, None
    for p in probes:
        at = p - a.warm
        if at < head:
            raise SystemExit(f"--every {a.every} must be more than --warm {a.warm}: a leaned fork would start behind its past's head")
        m.set(0.0)
        m.feed(E, head, at)
        m.set(a.lean)
        m.feed(L, head, at, one_by_one=True)
        got = {}
        for name, src in (("LL", L), ("LE", E)):
            m.set(a.lean)
            m.fork(src, F, at)
            got[name] = m.feed(F, at, p + 1, one_by_one=True, keep=(p,))[p]
        m.set(0.0)
        m.feed(E, at, p)
        m.set(a.lean)
        m.feed(L, at, p, one_by_one=True)
        for name, src in (("EE", E), ("EL", L)):
            m.set(0.0)
            m.fork(src, F, p)
            got[name] = m.feed(F, p, p + 1, one_by_one=True, keep=(p,))[p]
        m.set(0.0)
        got["EE'"] = m.feed(E, p, p + 1, keep=(p,))[p]
        m.set(a.lean)
        got["LL'"] = m.feed(L, p, p + 1, one_by_one=True, keep=(p,))[p]
        head = p + 1
        lp = {k: logp(got[k]) for k in KINDS}
        w = int(m.ids[p + 1])
        rows.append({"pos": p, "leaned": p + 1 - n0, "top": float(np.exp(lp["EE"].max())), "first": {k: int(lp[k].argmax()) for k in KINDS},
                     "written": {k: float(lp[k][w]) for k in KINDS}, "kl": {k: kl(lp["EE"], lp[k]) for k in KINDS if k != "EE"}})  # fmt: skip
        if head - saved >= a.block or p == probes[-1]:
            doc = {"config": a.config or a.model, "split": m.split, "lean": a.lean, "warm": a.warm, "prompt": n0, "n_vocab": n_vocab, "complete": p == probes[-1], "rows": rows}
            Path(a.out).write_text(json.dumps(doc))
            el, saved = time.time() - t0, head
            print(f"  {head - n0}/{end - n0} tokens, {len(rows)} positions, {el / 60:.1f} min, about {el / 60 * (end - head) / (head - n0):.1f} left", flush=True)
    m.close()
    return verdict(doc)


def verdict(doc: dict, say=print) -> int:
    """0 DOES NOT HARM, 1 HARMS, 3 CANNOT SAY."""
    if not doc["complete"]:
        say("not complete: no verdict")
        return 3
    every = doc["rows"]
    rows = [r for r in every if r["top"] < P_OPEN]
    if len(rows) < 100:
        say(f"{len(rows)} open positions, 100 are wanted: CANNOT SAY")
        return 3
    rng = np.random.default_rng(20261225)
    D = {k: np.array([r["kl"][k] for r in rows]) for k in ("EL", "LL", "LE", "EE'", "LL'")}
    W = {k: np.array([r["written"][k] for r in rows]) for k in KINDS}
    n, blocks = len(rows), -(-len(rows) // BLOCK)
    at = (rng.integers(0, n, (DRAWS, blocks))[:, :, None] + np.arange(BLOCK)) % n
    at = at.reshape(DRAWS, -1)[:, :n]

    def ratio(x, y, q):
        r = np.percentile(x[at], q, axis=1) / np.maximum(np.percentile(y[at], q, axis=1), 1e-12)
        return float(np.percentile(x, q) / max(np.percentile(y, q), 1e-12)), *(float(v) for v in np.percentile(r, [2.5, 97.5]))

    say(f"{len(every)} positions, {n} open; median KL from EE: " + ", ".join(f"{k} {np.median(D[k]):.5f}" for k in D))
    said, worst = {}, False
    for name, k in (("A  stepping back", "EL"), ("B  stepping up", "LE")):
        for q in (50, 90):
            r, lo, hi = ratio(D[k], D["LL"], q)
            said[f"{name}, p{q}"] = hi <= CLOSE
            worst |= lo > CLOSE
            say(f"[{'ok' if hi <= CLOSE else 'no'}] {name}: D({k}) / D(LL) at p{q} {r:.2f} ({lo:.2f} to {hi:.2f}), {CLOSE} allowed")
        gap = W["LL"] - W[k]  # how much more the mix loses on the written token than staying does
        hi = float(np.percentile(gap[at].mean(axis=1), 97.5))
        said[f"C  {k}"] = hi <= FALL
        say(f"[{'ok' if hi <= FALL else 'no'}] C  the written tokens: EE to {k} {np.mean(W[k] - W['EE']):+.4f} nats, EE to LL {np.mean(W['LL'] - W['EE']):+.4f}; the difference at most {hi:.4f}")
        odd = [r["pos"] for r in every if r["written"][k] < min(r["written"]["EE"], r["written"]["LL"]) + np.log(0.01)]
        ok = len(odd) <= SURPRISE * len(every)
        said[f"D  {k}"] = ok
        worst |= not ok
        say(f"[{'ok' if ok else 'no'}] D  surprises of {k}'s own: {len(odd)} of {len(every)} {odd[:8]}")
    third = n // 3
    first, last = D["EL"][:third], D["EL"][-third:]
    i, j = (rng.integers(0, third, (DRAWS, third)) for _ in range(2))
    g = np.median(last[j], axis=1) / np.maximum(np.median(first[i], axis=1), 1e-12)
    r, lo = float(np.median(last) / max(np.median(first), 1e-12)), float(np.percentile(g, 2.5))
    said["E"] = r <= GROWTH or lo < GROWTH
    say(f"[{'ok' if said['E'] else 'no'}] E  growth: the last third's median D(EL) is {r:.2f} times the first's (from {lo:.2f})")
    word, code = ("DOES NOT HARM", 0) if all(said.values()) else ("HARMS", 1) if worst else ("CANNOT SAY", 3)
    say(f"beside it: stepping back leaves {np.median(D['EL']) / max(np.median(D['LL']), 1e-12):.0%} of the lean's distance; the exact floor is {np.median(D[chr(69) * 2 + chr(39)]):.5f}, "
        f"a leaned token drawn again moves {np.median(np.abs(D['LL'] - D[chr(76) * 2 + chr(39)])):.5f}")  # fmt: skip
    say(word)
    return code


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("steps", "span", "verdict"))
    ap.add_argument("done", nargs="?", help="verdict: a finished span")
    ap.add_argument("--config")
    ap.add_argument("--bundle", help="a bundle's name or path, in place of the config's")
    ap.add_argument("--model", help="a rehearsal on the CPU: a GGUF, with --slots and --text")
    ap.add_argument("--slots", type=int)
    ap.add_argument("--n-ctx", type=int)
    ap.add_argument("--ids", help="read_same_text.py's ids: the recorded turn")
    ap.add_argument("--text")
    ap.add_argument("--out")
    ap.add_argument("--prompt", type=int, help="tokens of the text's prompt read before the first forced one (steps: 512; span: all)")
    ap.add_argument("--leans", default="0,0.5,0,1,0,2,4,8,16,resident,0")
    ap.add_argument("--tokens", type=int, default=128, help="steps: forced tokens an arm")
    ap.add_argument("--skip", type=int, default=16, help="steps: tokens of an arm left out of its loads and speed")
    ap.add_argument("--lean", type=float, default=1.0, help="span: the session's lean")
    ap.add_argument("--leaned", type=int, default=6144, help="span: tokens written one a pass at the lean")
    ap.add_argument("--every", type=int, default=8, help="span: a position in so many")
    ap.add_argument("--block", type=int, default=256, help="span: tokens between two writes of the record")
    ap.add_argument("--warm", type=int, default=4)
    a = ap.parse_args()
    if a.what == "verdict":
        return verdict(json.load(open(a.done)))
    if bool(a.config) == bool(a.model) or not a.out or bool(a.ids) == bool(a.text) or (a.model and not a.slots):
        raise SystemExit("--out, one of --config and --model (with --slots), one of --ids and --text")
    if a.what == "steps":
        a.prompt = a.prompt or 512
    a.out = os.path.abspath(a.out)
    sys.path.insert(0, str(LLMVP))
    return steps(a) if a.what == "steps" else span(a)


if __name__ == "__main__":
    sys.exit(main())
