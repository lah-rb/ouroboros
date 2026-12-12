#!/usr/bin/env python3
"""Does a SHORT WINDOW after the level suffice when no message boundary is near? (follow-up to graft_probe.py)

On gpt-oss-20b the near-exact graft recomputed 19 tokens, which happened to end at the system message's close, so
the data could not tell "recompute to the message boundary" from "recompute a short window". Families whose level
opens the SAME message as the persona (gemma, chatml/step37, qwen38, deepseek4/41) decide it: there the message
boundary is the whole persona away. The operator (2026-12-04): "I approve the gemma ... 12b test and a qwen follow
up".

Models (attention-only; the qwen3.5/3.8 on the box are GDN hybrids, where a graft cannot be assembled at all):
  gemma12b   gemma-4-12b-it-qat: "<|think|>" (on) / the padded "  " (off) opens the system message, persona after.
  qwen3_06b  Qwen3-0.6B: the "/think" / "/no_think" soft switch opening the system message, persona after.
Both run under an OPEN gate, so the head alone decides thinking.

Phase 1, the window curve: target t built from the other level's pin by recomputing [p0, p0 + N) exactly and keeping
that pin's KV for the rest of the head, N in WINDOWS; trajectory KL against the exact head over E's own continuation
(first 128 tokens), 10 prompts, both directions.
Phase 2, quality: at W* (the smallest window whose mean KL is under KL_OK), the one-token graft and the exact head,
2 samples per prompt and direction: thought tokens and final answers; then --judge (3 blind Claude judges).

    cd llmvp && LD_LIBRARY_PATH=~/cuda-libs uv run python -u ../dev/effort_line/window_probe.py gemma12b
    cd llmvp && uv run python -u ../dev/effort_line/window_probe.py gemma12b --judge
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
sys.path.insert(0, str(HERE))

import graft_probe as gp  # noqa: E402  (PROMPTS, kl, softmax, the judge's shape)

OUT = HERE / "graft_probe"
WINDOWS = [1, 4, 8, 16, 32, 64, 256]
KL_OK = 0.02  # gpt-oss's message-tail graft: median 0.0089, max 0.019 over 20 rows
K_FORCED = 128
MAX_GEN = 3072
SAMPLES = 2


def _gemma_spec():
    from formats.registry import get_renderer

    r = get_renderer("gemma")
    persona = (LLMVP / "knowledge" / "SOUL.md").read_text()
    return dict(
        gguf=str(pathlib.Path.home() / "models/gemma-4-12b-it-qat/gemma-4-12b-it-qat-q4_0.gguf"),
        heads={"off": r.render_system(persona=persona, effort=0).removeprefix("<bos>"),
               "on": r.render_system(persona=persona, effort=100).removeprefix("<bos>")},
        add_bos=True,
        user=lambda q: r.render_user(q),
        gen="<|turn>model\n",  # the open gate: the head alone decides
        stops=["<turn|>"],
        split=_split_gemma,
        temp=1.0,
    )  # fmt: skip


def _qwen3_spec():
    persona = (LLMVP / "knowledge" / "SOUL.md").read_text()
    head = lambda sw: f"<|im_start|>system\n{sw}\n{persona}<|im_end|>\n"  # noqa: E731
    return dict(
        gguf=str(pathlib.Path.home() / "models/qwen3-0.6b/Qwen3-0.6B-Q8_0.gguf"),
        heads={"off": head("/no_think"), "on": head("/think")},
        add_bos=False,
        user=lambda q: f"<|im_start|>user\n{q}<|im_end|>\n",
        gen="<|im_start|>assistant\n",  # no <think> prefill: the switch decides
        stops=["<|im_end|>"],
        split=_split_think,
        temp=0.6,  # the Qwen3 card's thinking-mode temperature
        pad_to_equal=True,
    )  # fmt: skip


def _split_gemma(text: str) -> tuple[str, str]:
    t = text
    while t.startswith("<|channel>"):
        t = t[len("<|channel>") :]
    if t.startswith("thought"):
        body = t[len("thought") :]
        if "<channel|>" in body:
            th, ans = body.split("<channel|>", 1)
            return th.strip(), ans.split("<turn|>", 1)[0].strip()
        return body.strip(), ""
    if t.startswith("<channel|>"):
        t = t[len("<channel|>") :]
    return "", t.split("<turn|>", 1)[0].strip()


def _split_think(text: str) -> tuple[str, str]:
    if "<think>" in text and "</think>" in text:
        pre, rest = text.split("<think>", 1)
        th, ans = rest.split("</think>", 1)
        return th.strip(), ans.split("<|im_end|>", 1)[0].strip()
    return "", text.split("<|im_end|>", 1)[0].strip()


SPECS = {"gemma12b": _gemma_spec, "qwen3_06b": _qwen3_spec}


class Engine:
    def __init__(self, spec: dict):
        from inference.load_options import context_options, model_options
        from ouro_llama.compat import OuroLlama

        self.spec = spec
        # the load's settings as a config's model section names them (inference/load_options.py)
        m = {"n_gpu_layers": -1, "n_ctx": 16384, "n_batch": 2048, "n_ubatch": 512, "flash_attn_type": "on",
             "kv_unified": True, "swa_full": True}  # fmt: skip
        self.ll = OuroLlama(
            spec["gguf"], model_options(m), context_options(m, n_seq_max=16), bundle="moe-stream-ds41", seed=1,
            verbose=False,
        )  # fmt: skip
        self.ctx, self.nv = self.ll._ctx, self.ll._n_vocab
        heads = dict(spec["heads"])
        toks = {k: self.tok(v, bos=spec["add_bos"]) for k, v in heads.items()}
        if len(toks["on"]) != len(toks["off"]) and spec.get("pad_to_equal"):
            # pad the shorter switch with spaces until the token counts match (a splice needs equal lengths)
            short = "on" if len(toks["on"]) < len(toks["off"]) else "off"
            sw = {"on": "/think", "off": "/no_think"}[short]
            for n in range(1, 8):
                cand = heads[short].replace(f"{sw}\n", f"{sw}{' ' * n}\n", 1)
                if len(self.tok(cand, bos=spec["add_bos"])) == len(toks["off" if short == "on" else "on"]):
                    heads[short], toks[short] = cand, self.tok(cand, bos=spec["add_bos"])
                    break
        assert len(toks["on"]) == len(toks["off"]), f"heads differ in length: {len(toks['on'])} vs {len(toks['off'])}"
        self.head_tok, self.L = toks, len(toks["on"])
        diff = [i for i in range(self.L) if toks["on"][i] != toks["off"][i]]
        self.p0, self.p1 = diff[0], diff[-1] + 1
        self.stop = {self.tok(s)[0] for s in spec["stops"]}
        self.seq = {}
        for i, lv in enumerate(("off", "on")):
            self.reset(0)
            self.ll.eval(toks[lv])
            self.pin(f"E_{lv}", 1 + i)

    def tok(self, text: str, bos: bool = False) -> list[int]:
        return list(self.ll._model.tokenize(text.encode(), add_bos=bos, special=True))

    def reset(self, s: int) -> None:
        self.ctx.memory_seq_rm(s, 0, -1)
        if s == 0:
            self.ll.n_tokens = 0

    def pin(self, name: str, s: int) -> None:
        self.reset(s)
        self.ctx.memory_seq_cp(0, s, -1, -1)
        self.seq[name] = s

    def restore(self, name: str, head: list[int]) -> None:
        self.reset(0)
        self.ctx.memory_seq_cp(self.seq[name], 0, -1, -1)
        self.ll.n_tokens = len(head)
        self.ll.input_ids[: len(head)] = np.array(head, dtype=np.intc)

    def build_window(self, target: str, src: str, n: int, s: int) -> float:
        ht = self.head_tok[target]
        q = min(self.L, self.p0 + n)
        t0 = time.perf_counter()
        self.reset(0)
        self.ctx.memory_seq_cp(self.seq[f"E_{src}"], 0, 0, self.p0)
        self.ll.n_tokens = self.p0
        self.ll.input_ids[: self.p0] = np.array(ht[: self.p0], dtype=np.intc)
        self.ll.eval(ht[self.p0 : q])
        if q < self.L:
            self.ctx.memory_seq_cp(self.seq[f"E_{src}"], 0, q, self.L)
        self.ll.n_tokens = self.L
        self.ll.input_ids[: self.L] = np.array(ht, dtype=np.intc)
        dt = time.perf_counter() - t0
        self.pin(f"W{n}_{target}", s)
        return dt

    def last_logits(self) -> np.ndarray:
        return np.array(self.ll.scores[-1], dtype=np.float32)

    def forced(self, toks: list[int]) -> list[np.ndarray]:
        n = self.ll.n_tokens
        b = self.ll._batch
        b.reset()
        b.add_sequence(toks, [n + j for j in range(len(toks))], [0], [True] * len(toks))
        assert self.ctx.decode(b) == 0
        out = []
        for i in range(len(toks)):
            p = self.ctx.get_logits_ith(i)
            arr = np.ctypeslib.as_array(ctypes.cast(p, ctypes.POINTER(ctypes.c_float)), shape=(self.nv,))
            out.append(np.array(arr, dtype=np.float32))
        self.ll.n_tokens = n + len(toks)
        return out

    def generate(self, seed: int) -> tuple[list[int], str]:
        rng = np.random.default_rng(seed)
        out, logits = [], self.last_logits()
        for _ in range(MAX_GEN):
            t = int(rng.choice(self.nv, p=gp.softmax(logits.astype(np.float64) / self.spec["temp"])))
            out.append(t)
            if t in self.stop:
                break
            self.ll.eval([t])
            logits = self.last_logits()
        text = self.ll._model.detokenize(out, special=True)
        return out, text.decode("utf-8", "replace") if isinstance(text, bytes) else text


def run(model: str) -> None:
    spec = SPECS[model]()
    eng = Engine(spec)
    windows = [n for n in WINDOWS if eng.p0 + n < eng.L] + [eng.L - eng.p0]
    print(f"head {eng.L} tokens, level at {eng.p0}..{eng.p1}, windows {windows}", flush=True)
    seqs = iter(range(3, 16))
    build, curve = {}, {}
    for target, src in (("on", "off"), ("off", "on")):
        for n in windows:
            build[(target, n)] = eng.build_window(target, src, n, next(seqs))
        rows = []
        for pi, (prompt, _ref) in enumerate(gp.PROMPTS):
            turn = eng.tok(spec["user"](prompt) + spec["gen"])
            ht = eng.head_tok[target]
            eng.restore(f"E_{target}", ht)
            eng.ll.eval(turn)
            traj, _ = eng.generate(seed=10_000 + pi)
            traj = traj[:K_FORCED]
            dE = None
            row = {}
            for name in [f"E_{target}"] + [f"W{n}_{target}" for n in windows]:
                eng.restore(name, ht)
                eng.ll.eval(turn)
                d = [eng.last_logits()] + eng.forced(traj[:-1])
                if dE is None:
                    dE = d
                else:
                    row[name.split("_")[0]] = float(np.mean([gp.kl(dE[i], d[i]) for i in range(len(traj))]))
            rows.append(row)
        curve[target] = {f"W{n}": float(np.mean([r[f"W{n}"] for r in rows])) for n in windows}
        print(target, "build ms", {n: round(1000 * build[(target, n)], 1) for n in windows}, flush=True)
        print(target, "mean traj KL", {k: round(v, 4) for k, v in curve[target].items()}, flush=True)
        # free the window pins of this direction (seqs 3.. are reused)
        for n in windows:
            eng.reset(eng.seq.pop(f"W{n}_{target}"))
        seqs = iter(range(3, 16))
    # phase 2 at W*, the one-token graft and the exact head
    w_star = {t: next((n for n in windows if curve[t][f"W{n}"] < KL_OK), windows[-1]) for t in curve}
    print("W*", w_star, flush=True)
    path = OUT / f"{model}_window.jsonl"
    for target, src in (("on", "off"), ("off", "on")):
        ht = eng.head_tok[target]
        eng.build_window(target, src, 1, 13)
        if w_star[target] != 1:
            eng.build_window(target, src, w_star[target], 14)
        ctxs = {"E": f"E_{target}", "G": f"W1_{target}", "M": f"W{w_star[target]}_{target}"}
        for pi, (prompt, _ref) in enumerate(gp.PROMPTS):
            turn = eng.tok(spec["user"](prompt) + spec["gen"])
            row = dict(prompt=pi, target=target, w_star=w_star[target], gens={})
            for c, name in ctxs.items():
                for s in range(SAMPLES):
                    eng.restore(name, ht)
                    eng.ll.eval(turn)
                    toks, text = eng.generate(seed=1000 * pi + 10 * s + (0 if target == "on" else 5))
                    th, ans = spec["split"](text)
                    row["gens"][f"{c}{s}"] = dict(tokens=len(toks), thought_tokens=len(eng.tok(th)), final=ans, capped=len(toks) >= MAX_GEN)
            with path.open("a") as fh:
                fh.write(json.dumps(row) + "\n")
            print(f"{target:3s} p{pi}: " + " ".join(f"{k}:{v['thought_tokens']}" for k, v in row["gens"].items()), flush=True)
        for nm in ("W1", f"W{w_star[target]}"):
            key = f"{nm}_{target}"
            if key in eng.seq:
                eng.reset(eng.seq.pop(key))
    (OUT / f"{model}_window_curve.json").write_text(json.dumps(dict(
        head_tokens=eng.L, level_at=[eng.p0, eng.p1], windows=windows, curve=curve,
        build_ms={f"{t}_{n}": 1000 * v for (t, n), v in build.items()}, w_star=w_star), indent=1))  # fmt: skip


def judge(model: str, n_judges: int = 3) -> None:
    import asyncio
    import hashlib
    import random
    import re
    import tempfile

    rows = [json.loads(x) for x in (OUT / f"{model}_window.jsonl").read_text().splitlines()]
    jpath = OUT / f"{model}_window_judgements.jsonl"
    sem = asyncio.Semaphore(6)
    cwd = tempfile.mkdtemp(prefix="window_judge_")

    async def one(row: dict, jdx: int) -> None:
        q, ref = gp.PROMPTS[row["prompt"]]
        cands = {k: v["final"] for k, v in row["gens"].items()}
        order = sorted(cands)
        key = f"p{row['prompt']}_{row['target']}"
        random.Random(int(hashlib.sha256(f"{model}|{key}|{jdx}".encode()).hexdigest(), 16)).shuffle(order)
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
            proc = await asyncio.create_subprocess_exec(
                "claude", "-p", "--model", "claude-sonnet-5-5", "--output-format", "text", "--max-turns", "1",
                "--tools", "", "--strict-mcp-config", "--mcp-config", '{"mcpServers":{}}',
                "--system-prompt", "You are an impartial judge of answers. Reply in the exact format asked.",
                "--no-session-persistence", stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE, cwd=cwd,
            )  # fmt: skip
            out, _ = await proc.communicate(prompt.encode())
        raw = out.decode()
        scores = {}
        try:
            m = re.search(r"\{.*\}", raw, re.S)
            scores = {labels[k]: v for k, v in json.loads(m.group(0))["scores"].items() if k in labels}
        except Exception:  # noqa: BLE001
            pass
        with jpath.open("a") as fh:
            fh.write(json.dumps(dict(key=key, judge=jdx, scores=scores, raw=None if scores else raw[-300:])) + "\n")

    async def main() -> None:
        await asyncio.gather(*(one(r, j) for r in rows for j in range(n_judges)))

    asyncio.run(main())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=sorted(SPECS))
    ap.add_argument("--judge", action="store_true")
    a = ap.parse_args()
    judge(a.model) if a.judge else run(a.model)
