#!/usr/bin/env python3
"""Needs the llama_cpp fork (removed from LLMVP 2026-12-11): historical.

DFlash on a HYBRID target, outside the engine: does it draft, are the
drafts taken, is the text the same, and what does it do to tokens a second
with K streams in one batch?

The engine's own drafter (inference/speculative_dflash.DFlashDrafter) is
attached to a bare llama context that keeps a recurrent rollback ring
(n_rs_seq), and the engine's verify step is done by hand, greedy:

    rows of a stream in one batch:  last token, d1 .. dk
    accept drafts while the target's own pick is the next draft
    cut the rows past the last accepted one (tail seq_rm, inside the ring)

Greedy on both sides, so the drafted run must write the plain run's tokens
(a near tie may part them; the first difference is reported). Every cut's
return value is checked: a refusal ends the run.

  .venv/bin/python dev/dflash_hybrid_smoke.py TARGET.gguf DRAFTER.gguf \\
      [--streams 1,4,8,16] [--tokens 160] [--n-max 3] [--out rows.jsonl]
      [--override KEY=VALUE ...]

--override sets GGUF metadata over the files' own, for the target and the
drafter alike (model.kv_overrides): Qwen 4's tokenizer.ggml.pre=qwen35.

Needs the GPU to itself for timings worth reading: stop LLMVP first.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

QUESTIONS = [
    "Explain how a suspension bridge carries its load, in a few paragraphs.",
    "Write a short guide to keeping a sourdough starter alive.",
    "Describe the water cycle to a ten year old.",
    "What should a beginner know before buying a first telescope?",
    "Summarise the causes of the First World War in plain words.",
    "Give step by step instructions for changing a bicycle tyre.",
    "Explain what a binary search does and why it is fast.",
    "Describe how bees make honey.",
    "What is the difference between weather and climate?",
    "Write a friendly note on how to start running without getting hurt.",
    "Explain how a refrigerator keeps food cold.",
    "Describe the rules of chess to someone who has never played.",
    "How does a vaccine teach the body to defend itself?",
    "Explain compound interest with a small worked example.",
    "Describe how to brew a good cup of tea, and why each step matters.",
    "What makes a volcano erupt?",
]
# Qwen's chat form with the thought closed before it starts: thinking off.
TEMPLATE = (
    "<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
)


class Run:
    def __init__(
        self,
        target: str,
        drafter: str | None,
        n_seq: int,
        ring: int,
        n_max: int,
        overrides: dict | None = None,
    ):
        import llama_cpp
        import numpy as np
        from llama_cpp import _internals as internals

        self.lc, self.np = llama_cpp, np
        kw = {"n_rs_seq": ring} if ring else {}
        if overrides:
            kw["kv_overrides"] = dict(overrides)
        self.llm = llama_cpp.Llama(
            model_path=target,
            n_ctx=32768,
            n_batch=2048,
            n_ubatch=512,
            n_seq_max=n_seq,
            kv_unified=True,
            n_gpu_layers=-1,
            logits_all=False,
            seed=0,
            verbose=False,
            ctx_checkpoints=0,
            **kw,
        )
        self.ctx = self.llm._ctx
        self.n_vocab = int(self.llm.n_vocab())
        self.batch = internals.LlamaBatch(n_tokens=2048, embd=0, n_seq_max=n_seq)
        self.vocab = llama_cpp.llama_model_get_vocab(self.llm._model.model)
        self.ring = int(llama_cpp.llama_n_rs_seq(self.ctx.ctx))
        self.spec = None
        if drafter:
            from inference.speculative_dflash import DFlashDrafter

            self.spec = DFlashDrafter(
                self.llm, drafter, n_max=n_max, kv_overrides=overrides or None
            )

    def close(self):
        if self.spec is not None:
            self.spec.close()

    def tok(self, text: str) -> list[int]:
        return list(self.llm.tokenize(text.encode(), add_bos=False, special=True))

    def pick(self, i: int) -> int:
        p = self.ctx.get_logits_ith(i)
        if hasattr(p, "contents") or isinstance(p, ctypes._Pointer):
            return int(self.np.ctypeslib.as_array(p, shape=(self.n_vocab,)).argmax())
        return int(self.np.array(p[: self.n_vocab], dtype=self.np.float32).argmax())

    def decode(self, rows) -> None:
        self.batch.reset()
        for t, p, s, w in rows:
            self.batch.add_token(int(t), int(p), [int(s)], bool(w))
        ret = self.ctx.decode(self.batch)  # the drafter's hook is on this call
        if ret != 0:
            raise RuntimeError(f"decode returned {ret}")

    def generate(self, prompts: list[list[int]], n_tokens: int) -> dict:
        """K streams, one batch a step, greedy. With a drafter each stream's
        block is drafted and verified; without, one row a stream."""
        lc = self.lc
        self.ctx.memory_clear(True)
        streams = []
        t0 = time.perf_counter()
        for s, toks in enumerate(prompts):
            for i in range(0, len(toks), 512):
                chunk = toks[i : i + 512]
                self.decode(
                    [(t, i + j, s, i + j == len(toks) - 1) for j, t in enumerate(chunk)]
                )
            streams.append({"seq": s, "n_past": len(toks), "last": self.pick(len(toks) - 1 - (len(toks) - 1) // 512 * 512),
                            "out": [], "done": False})  # fmt: skip
        t_prefill = time.perf_counter() - t0
        for st in streams:
            st["out"].append(st["last"])
        drafted = accepted = steps = cuts = 0
        hist: dict = {}
        t0 = time.perf_counter()
        t_draft = 0.0
        while True:
            live = [st for st in streams if not st["done"]]
            if not live:
                break
            drafts = {}
            if self.spec is not None:
                td = time.perf_counter()
                items = [
                    (st["seq"], st["n_past"], st["last"],
                     min(self.spec.n_max, n_tokens - len(st["out"]) - 1))
                    for st in live
                    if n_tokens - len(st["out"]) - 1 > 0 and self.spec.covered(st["seq"], st["n_past"])
                ]  # fmt: skip
                drafts = self.spec.draft(items) if items else {}
                t_draft += time.perf_counter() - td
            rows, at = [], {}
            for st in live:
                at[st["seq"]] = len(rows)
                rows.append((st["last"], st["n_past"], st["seq"], True))
                for j, d in enumerate(drafts.get(st["seq"], [])):
                    rows.append((d, st["n_past"] + 1 + j, st["seq"], True))
            self.decode(rows)
            for st in live:
                d = drafts.get(st["seq"], [])
                base, took = at[st["seq"]], 0
                for j in range(len(d) + 1):
                    tok = self.pick(base + j)
                    st["out"].append(tok)
                    st["last"] = tok
                    if (
                        lc.llama_vocab_is_eog(self.vocab, tok)
                        or len(st["out"]) >= n_tokens
                    ):
                        st["done"] = True
                        took = j
                        break
                    if j < len(d) and tok == d[j]:
                        took = j + 1
                        continue
                    took = j
                    break
                st["n_past"] += 1 + took
                if d:
                    steps += 1
                    drafted += len(d)
                    accepted += took
                    hist[took] = hist.get(took, 0) + 1
                    if took < len(d):
                        cuts += 1
                        r = self.ctx.memory_seq_rm(st["seq"], st["n_past"], -1)
                        end = int(self.ctx.memory_seq_pos_max(st["seq"]))
                        if r is False or end != st["n_past"] - 1:
                            raise RuntimeError(
                                f"cut refused: seq {st['seq']} at {st['n_past']} "
                                f"({len(d) - took} rows), returned {r!r}, ends at {end}"
                            )
        dt = time.perf_counter() - t0
        n_out = sum(len(st["out"]) for st in streams)
        row = {
            "streams": len(streams),
            "tokens": n_out,
            "seconds": round(dt, 3),
            "tokens_per_second": round(n_out / dt, 2),
            "per_stream_tokens_per_second": round(n_out / dt / len(streams), 2),
            "prefill_seconds": round(t_prefill, 3),
            "outs": [st["out"] for st in streams],
        }
        if self.spec is not None:
            row.update(
                drafted=drafted,
                accepted=accepted,
                accept_rate=round(accepted / drafted, 4) if drafted else None,
                verify_steps=steps,
                tokens_per_step=round((accepted + steps) / steps, 3) if steps else None,
                accepted_hist=[hist.get(i, 0) for i in range(self.spec.n_max + 1)],
                cuts=cuts,
                draft_seconds=round(t_draft, 3),
                drafter=self.spec.stats(),
            )
        return row


def parse_overrides(items) -> dict:
    """KEY=VALUE pairs to a kv_overrides dict: true/false a bool, a whole
    number an int, a number with a point a float, else a string."""
    out = {}
    for item in items or []:
        key, sep, val = str(item).partition("=")
        if not sep or not key:
            raise SystemExit(f"--override {item!r}: KEY=VALUE")
        low = val.lower()
        if low in ("true", "false"):
            out[key] = low == "true"
            continue
        try:
            out[key] = int(val)
            continue
        except ValueError:
            pass
        try:
            out[key] = float(val) if "." in val else val
        except ValueError:
            out[key] = val
    return out


def child(a) -> int:
    counts = [int(x) for x in a.streams.split(",")]
    r = Run(a.target, a.drafter if a.mode == "dflash" else None, max(counts) + 1,
            a.n_max + 1 if a.mode != "plain" else 0, a.n_max,
            parse_overrides(a.override))  # fmt: skip
    out = {"mode": a.mode, "ring": r.ring, "n_max": a.n_max, "runs": []}
    try:
        prompts = [r.tok(TEMPLATE.format(q=q)) for q in QUESTIONS]
        r.generate(prompts[:1], 24)  # warm-up
        for k in counts:
            out["runs"].append(
                r.generate([prompts[i % len(prompts)] for i in range(k)], a.tokens)
            )
    except Exception as e:  # noqa: BLE001
        out["error"] = f"{type(e).__name__}: {e}"
    finally:
        r.close()
    print("ROW " + json.dumps(out), flush=True)
    return 0


def main() -> int:
    import subprocess

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("target")
    ap.add_argument("drafter")
    ap.add_argument("--streams", default="1,4,8,16")
    ap.add_argument("--tokens", type=int, default=160)
    ap.add_argument("--n-max", type=int, default=3)
    ap.add_argument("--mode", choices=("plain", "ring", "dflash"))
    ap.add_argument("--out")
    ap.add_argument("--override", action="append", default=[])
    a = ap.parse_args()
    if a.mode:
        return child(a)
    rows = {}
    # plain: today's context. ring: the ring alone. dflash: ring and drafter.
    for mode in ("plain", "ring", "dflash"):
        cmd = [sys.executable, "-u", __file__, a.target, a.drafter, "--mode", mode,
               "--streams", a.streams, "--tokens", str(a.tokens), "--n-max", str(a.n_max)]  # fmt: skip
        for item in a.override:
            cmd += ["--override", item]
        pr = subprocess.run(cmd, capture_output=True, text=True, timeout=7200)
        line = next((x for x in pr.stdout.splitlines() if x.startswith("ROW ")), "")
        rows[mode] = (
            json.loads(line[4:])
            if line
            else {"mode": mode, "crashed": pr.returncode,
                  "stderr_tail": (pr.stderr or "").strip().splitlines()[-10:]}  # fmt: skip
        )
    # the same tokens? (greedy on both sides)
    plain = {r["streams"]: r["outs"] for r in rows["plain"].get("runs", [])}
    for mode in ("ring", "dflash"):
        for r in rows[mode].get("runs", []):
            ref = plain.get(r["streams"])
            if ref is None:
                continue
            same, first = 0, None
            for s, (x, y) in enumerate(zip(ref, r["outs"])):
                n = next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), None)
                if n is None and len(x) == len(y):
                    same += 1
                elif first is None:
                    first = {
                        "stream": s,
                        "token": n if n is not None else min(len(x), len(y)),
                    }
            r["streams_identical_to_plain"] = same
            r["first_difference"] = first
    for mode in rows:
        for r in rows[mode].get("runs", []):
            r.pop("outs", None)
        print(json.dumps(rows[mode]), flush=True)
        if a.out:
            with open(a.out, "a") as fh:
                fh.write(json.dumps(rows[mode]) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
