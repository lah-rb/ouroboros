#!/usr/bin/env python3
"""The MESSAGE-TAIL graft on gpt-oss-20b, judged for quality against the exact head.

graft_depth_probe.py found that recomputing from the changed token to the end of ITS MESSAGE (the rest of the system
message: 19 tokens on gpt-oss, positions 40-58) and keeping every later head token's KV from the other level's pin
(the 1,838-token developer persona) gives near-exact behaviour: trajectory KL 0.0074 against 0.0012 for the exact
head, at 20 ms against 194 ms. This is that candidate on all 10 prompts, both targets (high from the low pin, low
from the high pin), 2 samples each: trajectory KL, reasoning tokens, and a blind quality judge (exact E vs
message-tail graft M) against the prompts.

    cd llmvp && LD_LIBRARY_PATH=~/cuda-libs uv run python -u ../dev/effort_line/near_graft_probe.py
    cd llmvp && uv run python -u ../dev/effort_line/near_graft_probe.py --judge
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import pathlib
import random
import re
import sys
import tempfile
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import graft_probe as gp  # noqa: E402

OUT = gp.OUT / "gptoss20b_near.jsonl"
JOUT = gp.OUT / "gptoss20b_near_judgements.jsonl"
SAMPLES = 2


def run() -> None:
    eng = gp.Engine()
    end_tok = eng.tok("<|end|>")[0]
    meta = {}
    for i, (t, src) in enumerate((("high", "low"), ("low", "high"))):
        ht = eng.head_tok[t]
        msg_end = next(j for j in range(eng.p1, eng.L) if ht[j] == end_tok) + 1
        t0 = time.perf_counter()
        eng.reset(0)
        eng.ctx.memory_seq_cp(eng.seq[f"E_{src}"], 0, 0, eng.p0)
        eng.ll.n_tokens = eng.p0
        eng.ll.input_ids[: eng.p0] = np.array(ht[: eng.p0], dtype=np.intc)
        eng.eval(ht[eng.p0 : msg_end])
        eng.ctx.memory_seq_cp(eng.seq[f"E_{src}"], 0, msg_end, eng.L)
        eng.ll.n_tokens = eng.L
        eng.ll.input_ids[: eng.L] = np.array(ht, dtype=np.intc)
        meta[t] = dict(recompute_tokens=msg_end - eng.p0, build_ms=1000 * (time.perf_counter() - t0))
        eng.pin(f"M_{t}", 6 + i)
    print("meta", json.dumps(meta), flush=True)
    for pi, (prompt, _ref) in enumerate(gp.PROMPTS):
        turn = eng.tok(eng.r.render_user(prompt) + eng.r.render_generation_prompt(100))
        for t in ("high", "low"):
            ht = eng.head_tok[t]
            eng.restore(f"E_{t}", ht)
            eng.eval(turn)
            traj, _ = eng.generate(seed=10_000 + pi)
            traj = traj[: gp.K_FORCED]
            dists = {}
            for name in (f"E_{t}", f"M_{t}"):
                eng.restore(name, ht)
                eng.eval(turn)
                dists[name] = [eng.last_logits()] + eng.forced(traj[:-1])
            tkl = float(np.mean([gp.kl(dists[f"E_{t}"][i], dists[f"M_{t}"][i]) for i in range(len(traj))]))
            row = dict(prompt=pi, target=t, traj_kl=tkl, meta=meta[t], gens={})
            for c in ("E", "M"):
                for s in range(SAMPLES):
                    eng.restore(f"{c}_{t}", ht)
                    eng.eval(turn)
                    toks, text = eng.generate(seed=1000 * pi + 10 * s + (0 if t == "high" else 5))
                    reasoning, final = gp.split_harmony(text)
                    row["gens"][f"{c}{s}"] = dict(tokens=len(toks), reasoning_tokens=len(eng.tok(reasoning)), final=final, capped=len(toks) >= gp.MAX_GEN)
            with OUT.open("a") as fh:
                fh.write(json.dumps(row) + "\n")
            print(f"p{pi} {t:4s}: traj KL {tkl:.4f} | " + " ".join(f"{k}:{v['reasoning_tokens']}" for k, v in row["gens"].items()), flush=True)


def judge(n_judges: int = 3) -> None:
    sem = asyncio.Semaphore(6)
    cwd = tempfile.mkdtemp(prefix="near_judge_")

    async def ask(prompt: str) -> str:
        proc = await asyncio.create_subprocess_exec(
            "claude", "-p", "--model", "claude-sonnet-5-5", "--output-format", "text", "--max-turns", "1",
            "--tools", "", "--strict-mcp-config", "--mcp-config", '{"mcpServers":{}}',
            "--system-prompt", "You are an impartial judge of answers. Reply in the exact format asked.",
            "--no-session-persistence", stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE, cwd=cwd,
        )  # fmt: skip
        out, _ = await proc.communicate(prompt.encode())
        return out.decode()

    async def one(row: dict, jdx: int) -> None:
        q, ref = gp.PROMPTS[row["prompt"]]
        cands = {k: v["final"] for k, v in row["gens"].items()}
        order = sorted(cands)
        key = f"p{row['prompt']}_{row['target']}"
        random.Random(int(hashlib.sha256(f"{key}|{jdx}".encode()).hexdigest(), 16)).shuffle(order)
        labels = {chr(65 + i): n for i, n in enumerate(order)}
        body = "\n\n".join(f"=== Answer {lab} ===\n{cands[n] or '(empty)'}" for lab, n in labels.items())
        refline = f"\nA correct answer: {ref}\n" if ref else ""
        keys = ", ".join(f'"{lab}": n' for lab in labels)
        prompt = (
            f"Judge independent answers to the same question.\n\nTHE QUESTION\n{q}\n{refline}\n{body}\n\n"
            "Score each answer from 1 (wrong or useless) to 10 (correct, complete, clear). Correctness first, then "
            f'completeness and clarity. Reply with ONLY a JSON object: {{"scores": {{{keys}}}}}'
        )
        async with sem:
            raw = await ask(prompt)
        scores = {}
        try:
            m = re.search(r"\{.*\}", raw, re.S)
            scores = {labels[k]: v for k, v in json.loads(m.group(0))["scores"].items() if k in labels}
        except Exception:  # noqa: BLE001
            pass
        with JOUT.open("a") as fh:
            fh.write(json.dumps(dict(key=key, judge=jdx, scores=scores, raw=None if scores else raw[-300:])) + "\n")

    async def main() -> None:
        rows = [json.loads(x) for x in OUT.read_text().splitlines()]
        await asyncio.gather(*(one(r, j) for r in rows for j in range(n_judges)))

    asyncio.run(main())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", action="store_true")
    a = ap.parse_args()
    judge() if a.judge else run()
