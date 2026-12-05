#!/usr/bin/env python3
"""How far past the changed token must a head be recomputed for the level to take? (follow-up to graft_probe.py)

graft_probe.py found that on gpt-oss-20b a one-token graft (only "low"/"high" recomputed, every later head token's KV
kept from the other level's pin) reasons like the pin it came from, not like the level it names. So the level acts
through the KV of the tokens AFTER the line. This measures the cost curve: recompute [p0, p0 + N) exactly and keep the
rest of the source pin's KV, for N = 1 (the graft), the rest of the system message, 64, 256, 1024, and the whole
tail (the exact head). Per N: the recompute time, the trajectory KL against the exact head, and reasoning tokens.

    cd llmvp && LD_LIBRARY_PATH=~/cuda-libs uv run python -u ../dev/effort_line/graft_depth_probe.py
"""

from __future__ import annotations

import json
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import graft_probe as gp  # noqa: E402

PROMPT_IDX = [0, 1, 5, 6]
SAMPLES = 2


def main() -> None:
    eng = gp.Engine()
    t, src = "high", "low"
    ht = eng.head_tok[t]
    # the end of the system message: the first <|end|> after the changed token
    end_tok = eng.tok("<|end|>")[0]
    sys_end = next(i for i in range(eng.p1, eng.L) if ht[i] == end_tok) + 1
    spans = sorted({1, sys_end - eng.p0, 64, 256, 1024, eng.L - eng.p0})
    spans = [n for n in spans if n <= eng.L - eng.p0]
    rows = []
    for n in spans:
        q = eng.p0 + n
        t0 = time.perf_counter()
        eng.reset(0)
        eng.ctx.memory_seq_cp(eng.seq[f"E_{src}"], 0, 0, eng.p0)
        eng.ll.n_tokens = eng.p0
        eng.ll.input_ids[: eng.p0] = np.array(ht[: eng.p0], dtype=np.intc)
        eng.eval(ht[eng.p0 : q])
        if q < eng.L:
            eng.ctx.memory_seq_cp(eng.seq[f"E_{src}"], 0, q, eng.L)
        eng.ll.n_tokens = eng.L
        eng.ll.input_ids[: eng.L] = np.array(ht, dtype=np.intc)
        build_s = time.perf_counter() - t0
        eng.pin("V", 6)
        per = []
        for pi in PROMPT_IDX:
            turn = eng.tok(eng.r.render_user(gp.PROMPTS[pi][0]) + eng.r.render_generation_prompt(100))
            eng.restore(f"E_{t}", ht)
            eng.eval(turn)
            traj, _ = eng.generate(seed=10_000 + pi)
            traj = traj[: gp.K_FORCED]
            dists = {}
            for name in (f"E_{t}", "V"):
                eng.restore(name, ht)
                eng.eval(turn)
                dists[name] = [eng.last_logits()] + eng.forced(traj[:-1])
            tkl = float(np.mean([gp.kl(dists[f"E_{t}"][i], dists["V"][i]) for i in range(len(traj))]))
            rts = []
            for s in range(SAMPLES):
                eng.restore("V", ht)
                eng.eval(turn)
                toks, text = eng.generate(seed=1000 * pi + 10 * s)
                reasoning, _final = gp.split_harmony(text)
                rts.append(len(eng.tok(reasoning)))
            per.append(dict(prompt=pi, traj_kl=tkl, reasoning_tokens=rts))
        row = dict(recompute_tokens=n, label="system tail" if n == sys_end - eng.p0 else ("exact" if q >= eng.L else ""),
                   build_s=build_s, mean_traj_kl=float(np.mean([p["traj_kl"] for p in per])),
                   mean_reasoning=float(np.mean([r for p in per for r in p["reasoning_tokens"]])), per=per)  # fmt: skip
        rows.append(row)
        print(f"N={n:5d} {row['label']:11s} build {1000 * build_s:7.1f} ms  traj KL {row['mean_traj_kl']:.4f}  reasoning {row['mean_reasoning']:.0f}", flush=True)
    out = gp.OUT / "gptoss20b_depth.json"
    out.write_text(json.dumps(dict(head_tokens=eng.L, changed_at=eng.p0, system_end=sys_end, rows=rows), indent=1))


if __name__ == "__main__":
    main()
