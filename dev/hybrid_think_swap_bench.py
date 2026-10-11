#!/usr/bin/env python3
"""Thinking-level swaps on a HYBRID model (operator, 2026-10-11; results in dev/caching/HYBRID.md §6).

Two different swaps exist, by family, and both are measured here on Qwen3.5-0.8B (GDN),
CPU only:

  gate  QWEN-NATIVE. Qwen 3.5 is a gate family: the thinking level lives in the PER-TURN
        assistant prefill ('<think>\\n' open vs '<think>\\n\\n</think>\\n\\n' closed), not in
        the cached system head, so a mid-session switch is just the next turn's prompt.
        Runs the real LLMVP backend in-process (pool | batched hybrid) with two concurrent
        4-turn sessions alternating reasoning high/low in opposite orders, and records per
        turn: tokens generated, reasoning captured, the seat's live KV length (prior-turn
        reasoning cannot be stripped on a batched hybrid seat -- tail surgery).
  head  THE HEAD SWAP, for families whose level lives IN the system head (harmony's
        'Reasoning:' line, step-3.7's dial). Low-level, one context, several sequences:
          H1  fork the level's pinned head into a seat at turn 0 == prefilling it there
          H2  mid-session switch by SPLICE (front seq_rm + whole cp of the other head --
              the pool path's swap, refused on hybrid seats)
          H3  mid-session switch by REPLAY (clear, fork the other head, re-prefill the
              history) -- the stateless-subset answer
        each teacher-forced against a fresh reference with the SAME prefill structure, at
        three history lengths, with the replay's cost timed against the history it re-reads.

    CUDA_VISIBLE_DEVICES= llmvp/.venv/bin/python dev/hybrid_think_swap_bench.py head
    CUDA_VISIBLE_DEVICES= llmvp/.venv/bin/python dev/hybrid_think_swap_bench.py gate --mode batched
    CUDA_VISIBLE_DEVICES= llmvp/.venv/bin/python dev/hybrid_think_swap_bench.py gate --mode pool
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import tempfile
import time

DEV = os.path.dirname(os.path.abspath(__file__))
LLMVP = os.path.join(os.path.dirname(DEV), "llmvp")
MODEL = os.path.expanduser("~/models/unsloth/Qwen3.5-0.8B-GGUF/Qwen3.5-0.8B-Q8_0.gguf")

# ── head swap (low level) ─────────────────────────────────────────────

NOTES = (
    "Reference notes. Quartz: strong Raman band near 464 cm-1 (Si-O-Si bend). Calcite: 1086 "
    "(carbonate symmetric stretch), lattice mode 282, in-plane bend 712. Gypsum: sulfate stretch "
    "1008. Olivine: doublet near 820 and 850, shifting with Mg/Fe. Hematite: 225, 245, 290, 410, "
    "610, and a two-magnon feature near 1320. "
) * 3
LEVEL_LINE = {
    "low": "Reasoning: low. Answer directly; think only as much as you must.",
    "high": "Reasoning: high. Think through every step in detail before you answer.",
}
QA = [
    ("Which mineral has its strongest Raman band at 1086?", "Calcite: the carbonate ion's symmetric stretch sits at 1086 cm-1."),
    ("And which shows a doublet near 820 and 850?", "Olivine; the doublet shifts with its magnesium to iron ratio."),
    ("Which one has a two-magnon feature?", "Hematite, near 1320 cm-1, beside bands at 225, 245, 290, 410 and 610."),
    ("What is the gypsum sulfate band?", "The sulfate symmetric stretch near 1008 cm-1."),
]  # fmt: skip
TURN2 = "Name the mineral with a band at 464 and say why in one sentence."


def _head_text(level: str) -> str:
    return f"<|im_start|>system\nYou are a helpful assistant. {LEVEL_LINE[level]}\n{NOTES}<|im_end|>\n"


def _hist_text(n_pairs: int) -> str:
    out = []
    for i in range(n_pairs):
        q, a = QA[i % len(QA)]
        out.append(
            f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"
            f"<think>\n\n</think>\n\n{a}<|im_end|>\n"
        )
    return "".join(out)


def cmd_head(a) -> int:
    sys.path.insert(0, DEV)
    import hybrid_seq_ops_probe as H

    p = H.Probe(a.model, n_seq=8, n_ctx=16384)

    def tok(text):  # chat markup: special tokens ON
        return list(p.llm.tokenize(text.encode(), add_bos=False, special=True))

    heads = {lv: tok(_head_text(lv)) for lv in ("low", "high")}
    # equal head length (the splice requires it): pad the shorter with filler
    lo, hi = heads["low"], heads["high"]
    filler = tok(" .")
    while len(lo) < len(hi):
        lo = lo[:-1] + filler + lo[-1:]
    while len(hi) < len(lo):
        hi = hi[:-1] + filler + hi[-1:]
    heads = {"low": lo[: len(hi)], "high": hi[: len(lo)]}
    hlen = len(heads["low"])
    assert len(heads["high"]) == hlen
    turn2 = tok(f"<|im_start|>user\n{TURN2}<|im_end|>\n<|im_start|>assistant\n<think>\n")
    rows = []

    def timed(fn):
        t = time.perf_counter()
        r = fn()
        return r, (time.perf_counter() - t) * 1000

    # H1: turn-0 fork of each level's pinned head, vs prefilling it in place
    p.clear()
    head_seq = {"low": 6, "high": 7}
    for lv, seq in head_seq.items():
        p.prefill(seq, heads[lv], 0)
    for lv in ("low", "high"):
        ref = p.reference(heads[lv] + turn2, parts=[hlen])
        for lv2, seq in head_seq.items():
            p.prefill(seq, heads[lv2], 0)
        (_, fork_ms) = timed(lambda: (p.ctx.memory_seq_rm(1, -1, -1), p.ctx.memory_seq_cp(head_seq[lv], 1, -1, -1)))
        lg = p.prefill(1, turn2, hlen)
        g = p.forced([{"seq": 1, "pos": hlen + len(turn2), "first_logits": lg, "ref": ref[0], "ref_logits": ref[1]}])[0]
        p.clear()
        _, pre_ms = timed(lambda: p.prefill(1, heads[lv], 0))
        p.clear()
        rows.append({"check": "H1 turn-0 fork", "level": lv, "head_tokens": hlen, "fork_ms": round(fork_ms, 2),
                     "prefill_head_ms": round(pre_ms, 1), **{k: g[k] for k in ("ok", "max_dlogit", "argmax_ok")}})  # fmt: skip

    # the second-level answers differ: H2/H3 switch low -> high after a history built under low
    for n_pairs in a.histories:
        hist = tok(_hist_text(n_pairs))
        ref = p.reference(heads["high"] + hist + turn2, parts=[hlen, len(hist)])
        # pinned heads
        p.clear()
        for lv, seq in head_seq.items():
            p.prefill(seq, heads[lv], 0)
        # the session: head(low) + history on seat 1
        p.ctx.memory_seq_cp(head_seq["low"], 1, -1, -1)
        p.prefill(1, hist, hlen)
        # H2 splice: front rm + whole cp of the other head (the pool path's swap)
        _, splice_ms = timed(lambda: (p.ctx.memory_seq_rm(1, 0, hlen), p.ctx.memory_seq_cp(head_seq["high"], 1, -1, -1)))
        pm = H._pos_max(p, 1)
        try:
            lg = p.prefill(1, turn2, hlen + len(hist))
            g2 = p.forced([{"seq": 1, "pos": hlen + len(hist) + len(turn2), "first_logits": lg,
                            "ref": ref[0], "ref_logits": ref[1]}])[0]  # fmt: skip
            splice = {k: g2[k] for k in ("ok", "max_dlogit", "argmax_ok", "first_bad")}
        except Exception as e:  # noqa: BLE001
            splice = {"ok": False, "error": f"{type(e).__name__}: {e}"[:160]}
        # H3 replay: clear, fork the other head, re-prefill the history
        def replay():
            p.ctx.memory_seq_rm(2, -1, -1)
            p.ctx.memory_seq_cp(head_seq["high"], 2, -1, -1)
            return p.prefill(2, hist, hlen)

        _, replay_ms = timed(replay)
        lg = p.prefill(2, turn2, hlen + len(hist))
        g3 = p.forced([{"seq": 2, "pos": hlen + len(hist) + len(turn2), "first_logits": lg,
                        "ref": ref[0], "ref_logits": ref[1]}])[0]  # fmt: skip
        rows.append({"check": "H2/H3 mid-session low->high", "history_tokens": len(hist), "head_tokens": hlen,
                     "splice": {**splice, "ms": round(splice_ms, 2), "pos_max_after": pm},
                     "replay": {**{k: g3[k] for k in ("ok", "max_dlogit", "argmax_ok")}, "ms": round(replay_ms, 1),
                                "tokens_reprefilled": len(hist)}})  # fmt: skip
    for r in rows:
        print(json.dumps(r))
    if a.out:
        with open(a.out, "a") as fh:
            for r in rows:
                fh.write(json.dumps({"bench": "head", **r}) + "\n")
    return 0


# ── gate swap (qwen-native, the real engine) ──────────────────────────

GATE_TURNS = [
    "In one sentence, what does a Raman band at 1086 cm-1 indicate?",
    "Is that mineral harder or softer than quartz?",
    "Name one place it forms naturally.",
    "Summarise our conversation in one line.",
]


def cmd_gate(a) -> int:
    out_path = os.path.abspath(a.out) if a.out else ""
    os.chdir(LLMVP)
    sys.path.insert(0, LLMVP)
    import yaml

    from core.config import Config, set_config

    raw = yaml.safe_load(open("configs/qwen3.5-9b-3060.yaml"))
    m = raw["model"]
    name = "think-swap-" + a.mode
    m.update(name=name, path=a.model, n_ctx=16384, n_gpu_layers=0, seed=12345, kv_unified=True, n_batch=512)
    m.pop("kv_bytes_per_token_measured", None)
    if a.mode == "batched":
        m["hybrid_batched"] = True
    # the request's level must be HONORED (the base config's "off" routes every
    # request to low -- qwen's pre-closed block -- so nothing would ever swap)
    m["thinking"] = "per_request"
    raw["generation"].update(temperature_floor=0.0, session_temp_floor=0.0, degen_retry_enabled=False)
    raw["knowledge"]["tokens_bin"] = os.path.join(tempfile.gettempdir(), name + ".tokens.bin")
    raw["resources"].update(decode_mode=a.mode, max_concurrent_requests=2 if a.mode == "batched" else 1)
    raw["logging"] = {"enabled": False}
    set_config(Config(**raw))
    from core.inference import _get_backend
    from core.session_manager import SessionManager

    async def run():
        backend = await _get_backend()
        mgr = SessionManager(backend)

        async def sess(order):
            info = await mgr.start_session(ttl_seconds=600)
            turns = []
            for t, prompt in enumerate(GATE_TURNS):
                level = order[t % 2]
                t0 = time.monotonic()
                text, n, meta = await mgr.session_turn_complete(
                    info.session_id, prompt, max_tokens=a.max_tokens, temperature=1e-6, reasoning=level
                )
                st = mgr._sessions.get(info.session_id) if hasattr(mgr, "_sessions") else None
                inst = getattr(st, "instance", None)
                meta = meta if isinstance(meta, dict) else {}
                # thinking = what was generated beyond the answer itself
                ans_tok = len(backend._primary_instance.tokenize((text or "").encode(), add_bos=False, special=False)) if text else 0
                turns.append({"turn": t, "reasoning": level, "generated": n, "answer_tokens": ans_tok,
                              "think_tokens": max(0, n - ans_tok), "turn_stripped": meta.get("turn_stripped"),
                              "end_reason": meta.get("end_reason"), "kv_tokens_after": int(getattr(inst, "n_tokens", 0) or 0),
                              "wall_s": round(time.monotonic() - t0, 2), "answer": (text or "")[:90]})  # fmt: skip
            await mgr.end_session(info.session_id)
            return {"order": order, "turns": turns}

        if a.mode == "batched" and not a.serial:
            res = await asyncio.gather(sess(("high", "low")), sess(("low", "high")))
        else:
            res = [await sess(("high", "low")), await sess(("low", "high"))]
        eng = getattr(backend, "_engine", None)
        out = {"bench": "gate", "mode": a.mode, "serial": bool(a.serial or a.mode == "pool"), "sessions": res,
               "engine": eng.health().get("memory_profile") if eng else None}  # fmt: skip
        print("RESULT " + json.dumps(out), flush=True)
        if out_path:
            with open(out_path, "a") as fh:
                fh.write(json.dumps(out) + "\n")

    asyncio.run(run())
    os._exit(0)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("head")
    h.add_argument("--model", default=MODEL)
    h.add_argument("--histories", type=int, nargs="+", default=[1, 8, 24], help="Q/A pairs of history")
    h.add_argument("--out")
    g = sub.add_parser("gate")
    g.add_argument("--mode", choices=["pool", "batched"], required=True)
    g.add_argument("--model", default=MODEL)
    g.add_argument("--max-tokens", type=int, default=512)
    g.add_argument("--serial", action="store_true", help="batched: run the two sessions one after the other")
    g.add_argument("--out")
    a = ap.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) != "":
        print("refusing: CPU only -- run with CUDA_VISIBLE_DEVICES=", file=sys.stderr)
        return 2
    return cmd_head(a) if a.cmd == "head" else cmd_gate(a)


if __name__ == "__main__":
    sys.exit(main())
