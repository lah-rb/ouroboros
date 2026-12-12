#!/usr/bin/env python3
"""The GRAFT test on gpt-oss-20b: can a head for a new effort level be made by computing only the changed tokens?

The operator (2026-12-04): "run the graft test on gpt-oss-20b. In addition to exactness have the generated content
judged for quality against the prompts. In short, this is an economy play that should be supported where
available."

gpt-oss (harmony) writes "Reasoning: low|high" near the TOP of its system message, with the whole developer persona
after it, so an exact head for a new level recomputes nearly everything. The splice (llama_cpp_backend.
_splice_reasoning_head) already accepts STALE KV: it swaps a head under a live session body whose KV was computed
under the old head. A graft applies that standard inside the head: copy the source pin's KV for the shared prefix,
compute only the changed token(s) against it, copy the source pin's KV for every head token after them.

Part A, head creation (per prompt, target level t in {high, low}, source = the other level):
  E  exact head(t)                       full prefill (pinned at warmup today)
  G  graft head(t) from the head(source) pin   only the changed token computed; the rest is the source's KV
  S  stale: head(source) itself           the control: what a session serves when no swap happens
  - first-token KL(E||G), KL(E||S) after the same user turn + generation prompt;
  - trajectory KL: E's own continuation (first 128 tokens) teacher-forced under E, G and S, mean per-token KL;
  - sampled generations from each (reasoning tokens, final answers) for the blind quality judge.
Part B, the splice under a live body: a turn answered under head(low), then
  F  fresh: head(high) + that history re-evaluated + the next user turn (exact)
  P  splice: the live seq, its head span replaced by the head(high) pin, body kept stale, + the next user turn
  N  no swap: head(low) + history + the next user turn (control)

Through LLMVP's own binding (ouro_llama, bundle moe-stream-ds41) and LLMVP's harmony renderer (the bytes production
sends). Writes dev/effort_line/graft_probe/gptoss20b_{a,b}.jsonl. Judge with --judge after the run.

    cd llmvp && LD_LIBRARY_PATH=~/cuda-libs uv run python -u ../dev/effort_line/graft_probe.py [--samples 2]
    cd llmvp && uv run python -u ../dev/effort_line/graft_probe.py --judge
"""

from __future__ import annotations

import argparse
import ctypes
import json
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
LLMVP = HERE.parent.parent / "llmvp"
sys.path.insert(0, str(LLMVP))

GGUF = str(pathlib.Path.home() / "models/moe_stream/gpt-oss-20b/gpt-oss-20b-MXFP4.gguf")
OUT = HERE / "graft_probe"
LEVELS = {"low": 10, "high": 100}
K_FORCED = 128
MAX_GEN = 3072

PROMPTS = [
    ("A farmer has chickens and cows. Together they have 30 heads and 74 legs. How many chickens and how many cows?", "23 chickens and 7 cows"),
    ("A staircase has 12 steps. You can climb 1, 2, or 3 steps at a time, but you may never take two 3-step climbs in a row. How many distinct ways are there to climb it?", "821"),
    ("A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost?", "5 cents"),
    ("A clock shows 3:15. What is the angle in degrees between the hour hand and the minute hand?", "7.5 degrees"),
    ("What is the sum of all two-digit positive integers whose digits add up to 9?", "486"),
    ("A snail climbs 3 m up a 10 m well each day and slides back 2 m each night. On which day does it reach the top?", "day 8"),
    ("How many trailing zeros does 100! have?", "24"),
    ("Three boxes are labelled 'apples', 'oranges' and 'mixed', and every label is wrong. You may take one fruit from one box without looking inside. How do you relabel all three boxes correctly?", "draw from the box labelled 'mixed'"),
    ("Write a Python function that returns the longest palindromic substring of a string, and state its time complexity.", None),
    ("Explain to a 12-year-old, in three sentences, why the sky is blue.", None),
]
SPLICE_PAIRS = [
    ("Name one prime number between 20 and 30.", 1),
    ("Name one prime number between 20 and 30.", 5),
    ("Name one prime number between 20 and 30.", 6),
    ("Name one prime number between 20 and 30.", 7),
]  # (first turn answered under low, index into PROMPTS for the second turn after the splice)


def softmax(x: np.ndarray) -> np.ndarray:
    z = x - x.max()
    e = np.exp(z)
    return e / e.sum()


def kl(p_logits: np.ndarray, q_logits: np.ndarray) -> float:
    p, q = softmax(p_logits.astype(np.float64)), softmax(q_logits.astype(np.float64))
    return float(np.sum(p * (np.log(p + 1e-30) - np.log(q + 1e-30))))


class Engine:
    def __init__(self):
        from formats.registry import get_renderer
        from inference.load_options import context_options, model_options
        from ouro_llama.compat import OuroLlama

        self.r = get_renderer("harmony")
        # the load's settings as a config's model section names them (inference/load_options.py)
        m = {"n_gpu_layers": -1, "n_ctx": 24576, "n_batch": 2048, "n_ubatch": 512, "flash_attn_type": "on",
             "kv_unified": True, "swa_full": True}  # fmt: skip
        self.ll = OuroLlama(
            GGUF, model_options(m), context_options(m, n_seq_max=16), bundle="moe-stream-ds41", seed=1,
            verbose=False,
        )  # fmt: skip
        self.ctx = self.ll._ctx
        self.nv = self.ll._n_vocab
        persona = (LLMVP / "knowledge" / "SOUL.md").read_text()
        self.head_tok = {lv: self.tok(self.r.render_system(persona=persona, effort=e)) for lv, e in LEVELS.items()}
        a, b = self.head_tok["low"], self.head_tok["high"]
        assert len(a) == len(b), "heads differ in length: a graft needs equal lengths"
        self.L = len(a)
        diff = [i for i in range(self.L) if a[i] != b[i]]
        self.p0, self.p1 = diff[0], diff[-1] + 1  # the changed span [p0, p1)
        self.stop = {self.tok("<|return|>")[0], self.tok("<|call|>")[0]}
        self.seq = {}
        # exact pins (what warmup builds today), timed
        self.t_exact = {}
        for i, lv in enumerate(("low", "high")):
            t0 = time.perf_counter()
            self.reset(0)
            self.eval(self.head_tok[lv])
            self.t_exact[lv] = time.perf_counter() - t0
            self.pin(f"E_{lv}", 1 + i)
        # grafts: the source pin's prefix, the changed tokens computed, the source pin's suffix
        self.t_graft = {}
        for i, (t, src) in enumerate((("high", "low"), ("low", "high"))):
            t0 = time.perf_counter()
            self.reset(0)
            self.ctx.memory_seq_cp(self.seq[f"E_{src}"], 0, 0, self.p0)
            self.ll.n_tokens = self.p0
            self.ll.input_ids[: self.p0] = np.array(self.head_tok[t][: self.p0], dtype=np.intc)
            self.eval(self.head_tok[t][self.p0 : self.p1])
            self.ctx.memory_seq_cp(self.seq[f"E_{src}"], 0, self.p1, self.L)
            self.ll.n_tokens = self.L
            self.ll.input_ids[: self.L] = np.array(self.head_tok[t], dtype=np.intc)
            self.t_graft[t] = time.perf_counter() - t0
            self.pin(f"G_{t}", 3 + i)

    def tok(self, text: str) -> list[int]:
        return list(self.ll._model.tokenize(text.encode(), add_bos=False, special=True))

    def reset(self, s: int) -> None:
        self.ctx.memory_seq_rm(s, 0, -1)
        if s == 0:
            self.ll.n_tokens = 0

    def eval(self, toks) -> None:
        self.ll.eval(list(toks))

    def pin(self, name: str, s: int) -> None:
        self.reset(s)
        self.ctx.memory_seq_cp(0, s, -1, -1)
        self.seq[name] = s

    def restore(self, name: str, head_tokens: list[int]) -> None:
        self.reset(0)
        self.ctx.memory_seq_cp(self.seq[name], 0, -1, -1)
        self.ll.n_tokens = len(head_tokens)
        self.ll.input_ids[: len(head_tokens)] = np.array(head_tokens, dtype=np.intc)

    def last_logits(self) -> np.ndarray:
        return np.array(self.ll.scores[-1], dtype=np.float32)

    def forced(self, toks: list[int]) -> list[np.ndarray]:
        """Decode ``toks`` after the live position with logits at every position."""
        n = self.ll.n_tokens
        b = self.ll._batch
        b.reset()
        b.add_sequence(toks, [n + j for j in range(len(toks))], [0], [True] * len(toks))
        rc = self.ctx.decode(b)
        assert rc == 0, rc
        out = []
        for i in range(len(toks)):
            p = self.ctx.get_logits_ith(i)
            arr = np.ctypeslib.as_array(ctypes.cast(p, ctypes.POINTER(ctypes.c_float)), shape=(self.nv,))
            out.append(np.array(arr, dtype=np.float32))
        self.ll.n_tokens = n + len(toks)
        return out

    def generate(self, seed: int) -> tuple[list[int], str]:
        rng = np.random.default_rng(seed)
        out = []
        logits = self.last_logits()
        for _ in range(MAX_GEN):
            t = int(rng.choice(self.nv, p=softmax(logits.astype(np.float64))))  # temperature 1.0, top_p 1.0
            out.append(t)
            if t in self.stop:
                break
            self.eval([t])
            logits = self.last_logits()
        text = self.ll._model.detokenize(out, special=True)
        return out, text.decode("utf-8", "replace") if isinstance(text, bytes) else text


def split_harmony(text: str) -> tuple[str, str]:
    """(reasoning, final answer) of a harmony generation."""
    final_tag = "<|channel|>final<|message|>"
    reasoning, final = text, ""
    if final_tag in text:
        reasoning, final = text.split(final_tag, 1)
    for t in ("<|return|>", "<|call|>", "<|end|>"):
        final = final.split(t, 1)[0]
    reasoning = reasoning.replace("<|channel|>analysis<|message|>", "").split("<|end|>", 1)[0]
    return reasoning.strip(), final.strip()


def part_a(eng: Engine, samples: int, path: pathlib.Path) -> None:
    for pi, (prompt, _ref) in enumerate(PROMPTS):
        turn = eng.tok(eng.r.render_user(prompt) + eng.r.render_generation_prompt(100))
        for t, src in (("high", "low"), ("low", "high")):
            ctxs = {"E": (f"E_{t}", eng.head_tok[t]), "G": (f"G_{t}", eng.head_tok[t]), "S": (f"E_{src}", eng.head_tok[src])}
            first = {}
            for c, (name, ht) in ctxs.items():
                eng.restore(name, ht)
                eng.eval(turn)
                first[c] = eng.last_logits()
            # E's own trajectory, then teacher-forced under each context
            eng.restore(*ctxs["E"])
            eng.eval(turn)
            traj, _ = eng.generate(seed=10_000 + pi)
            traj = traj[:K_FORCED]
            dist = {}
            for c, (name, ht) in ctxs.items():
                eng.restore(name, ht)
                eng.eval(turn)
                dist[c] = [eng.last_logits()] + eng.forced(traj[:-1])
            traj_kl = {c: float(np.mean([kl(dist["E"][i], dist[c][i]) for i in range(len(traj))])) for c in ("G", "S")}
            row = dict(part="A", prompt=pi, target=t, source=src,
                       first_kl={"G": kl(first["E"], first["G"]), "S": kl(first["E"], first["S"])},
                       first_argmax_equal={c: bool(first["E"].argmax() == first[c].argmax()) for c in ("G", "S")},
                       traj_kl=traj_kl, gens={})  # fmt: skip
            for c, (name, ht) in ctxs.items():
                for s in range(samples):
                    eng.restore(name, ht)
                    eng.eval(turn)
                    toks, text = eng.generate(seed=1000 * pi + 10 * s + (0 if t == "high" else 5))
                    reasoning, final = split_harmony(text)
                    row["gens"][f"{c}{s}"] = dict(tokens=len(toks), reasoning_tokens=len(eng.tok(reasoning)), final=final, capped=len(toks) >= MAX_GEN)
            with path.open("a") as fh:
                fh.write(json.dumps(row) + "\n")
            print(f"A p{pi} {t:4s}: first KL G {row['first_kl']['G']:.4f} S {row['first_kl']['S']:.4f} | traj KL G {traj_kl['G']:.4f} S {traj_kl['S']:.4f} | "
                  + " ".join(f"{k}:{v['reasoning_tokens']}" for k, v in row["gens"].items()), flush=True)  # fmt: skip


def part_b(eng: Engine, samples: int, path: pathlib.Path) -> None:
    for qi, (first_q, pi) in enumerate(SPLICE_PAIRS):
        u1 = eng.tok(eng.r.render_user(first_q) + eng.r.render_generation_prompt(10))
        eng.restore("E_low", eng.head_tok["low"])
        eng.eval(u1)
        a1_toks, a1_text = eng.generate(seed=777 + qi)
        _r, a1_final = split_harmony(a1_text)
        hist = eng.tok(eng.r.render_user(first_q)) + eng.tok(
            "<|start|>assistant<|channel|>final<|message|>" + a1_final + "<|end|>"
        )
        u2 = eng.tok(eng.r.render_user(PROMPTS[pi][0]) + eng.r.render_generation_prompt(100))

        def ctx(kind: str) -> None:
            if kind == "F":
                eng.restore("E_high", eng.head_tok["high"])
                eng.eval(hist)
            elif kind == "N":
                eng.restore("E_low", eng.head_tok["low"])
                eng.eval(hist)
            else:  # P: the live low session, its head span replaced by the high pin (body kept)
                eng.restore("E_low", eng.head_tok["low"])
                eng.eval(hist)
                eng.ctx.memory_seq_rm(0, 0, eng.L)
                eng.ctx.memory_seq_cp(eng.seq["E_high"], 0, 0, eng.L)
                eng.ll.input_ids[: eng.L] = np.array(eng.head_tok["high"], dtype=np.intc)
            eng.eval(u2)

        first = {}
        for k in ("F", "P", "N"):
            ctx(k)
            first[k] = eng.last_logits()
        row = dict(part="B", pair=qi, prompt=pi, first_q=first_q,
                   first_kl={"P": kl(first["F"], first["P"]), "N": kl(first["F"], first["N"])}, gens={})  # fmt: skip
        for k in ("F", "P", "N"):
            for s in range(samples):
                ctx(k)
                toks, text = eng.generate(seed=5000 + 100 * qi + s)
                reasoning, final = split_harmony(text)
                row["gens"][f"{k}{s}"] = dict(tokens=len(toks), reasoning_tokens=len(eng.tok(reasoning)), final=final, capped=len(toks) >= MAX_GEN)
        with path.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(f"B pair {qi}: first KL P {row['first_kl']['P']:.4f} N {row['first_kl']['N']:.4f} | "
              + " ".join(f"{k}:{v['reasoning_tokens']}" for k, v in row["gens"].items()), flush=True)  # fmt: skip


def run(samples: int) -> None:
    OUT.mkdir(exist_ok=True)
    eng = Engine()
    meta = dict(L=eng.L, changed_span=[eng.p0, eng.p1], t_exact_s=eng.t_exact, t_graft_s=eng.t_graft)
    (OUT / "gptoss20b_meta.json").write_text(json.dumps(meta, indent=1))
    print("meta", json.dumps(meta), flush=True)
    part_a(eng, samples, OUT / "gptoss20b_a.jsonl")
    part_b(eng, samples, OUT / "gptoss20b_b.jsonl")


# ── the blind quality judge ───────────────────────────────────────────────────────────────


def judge(n_judges: int) -> None:
    import asyncio
    import hashlib
    import random
    import re
    import tempfile

    sem = asyncio.Semaphore(6)
    cwd = tempfile.mkdtemp(prefix="graft_judge_")
    out_path = OUT / "gptoss20b_judgements.jsonl"
    done = set()
    if out_path.exists():
        done = {(j["part"], j["key"], j["judge"]) for j in map(json.loads, out_path.read_text().splitlines())}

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

    async def one(part: str, key: str, question: str, ref, cands: dict, jdx: int) -> None:
        if (part, key, jdx) in done:
            return
        names = sorted(cands)
        order = names[:]
        random.Random(int(hashlib.sha256(f"{key}|{jdx}".encode()).hexdigest(), 16)).shuffle(order)
        labels = {chr(65 + i): n for i, n in enumerate(order)}
        body = "\n\n".join(f"=== Answer {lab} ===\n{cands[n] or '(empty)'}" for lab, n in labels.items())
        refline = f"\nA correct answer: {ref}\n" if ref else ""
        keys = ", ".join(f'"{lab}": n' for lab in labels)
        prompt = (
            f"Judge independent answers to the same question.\n\nTHE QUESTION\n{question}\n{refline}\n{body}\n\n"
            "Score each answer from 1 (wrong or useless) to 10 (correct, complete, clear). Correctness first, then "
            f'completeness and clarity. Reply with ONLY a JSON object: {{"scores": {{{keys}}}}}'
        )
        async with sem:
            raw = await ask(prompt)
        m = re.search(r"\{.*\}", raw, re.S)
        scores = {}
        try:
            scores = {labels[k]: v for k, v in json.loads(m.group(0))["scores"].items() if k in labels}
        except Exception:  # noqa: BLE001
            pass
        with out_path.open("a") as fh:
            fh.write(json.dumps(dict(part=part, key=key, judge=jdx, scores=scores, raw=None if scores else raw[-300:])) + "\n")

    async def main() -> None:
        jobs = []
        for row in map(json.loads, (OUT / "gptoss20b_a.jsonl").read_text().splitlines()):
            q, ref = PROMPTS[row["prompt"]]
            cands = {k: v["final"] for k, v in row["gens"].items()}
            for j in range(n_judges):
                jobs.append(one("A", f"p{row['prompt']}_{row['target']}", q, ref, cands, j))
        bpath = OUT / "gptoss20b_b.jsonl"
        if bpath.exists():
            for row in map(json.loads, bpath.read_text().splitlines()):
                q, ref = PROMPTS[row["prompt"]]
                cands = {k: v["final"] for k, v in row["gens"].items()}
                for j in range(n_judges):
                    jobs.append(one("B", f"pair{row['pair']}", q, ref, cands, j))
        await asyncio.gather(*jobs)

    asyncio.run(main())
    print("judged:", sum(1 for _ in out_path.read_text().splitlines()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=2)
    ap.add_argument("--judge", action="store_true")
    ap.add_argument("--judges", type=int, default=3)
    a = ap.parse_args()
    if a.judge:
        judge(a.judges)
    else:
        run(a.samples)
