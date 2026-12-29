#!/usr/bin/env python3
"""Score a requantised always-on part by reading known text, one load, exact routing (reference.yaml S12). bench.py runs it on the cards.

    score.py answers --model PART1 --bundle B --out answers.json [--questions FILE]
    score.py read    --model PART1 --bundle B --texts score.json --answers answers.json --ref DIR [--save-ref] --out ARM.npz [--ub 2048] [--slots 12] [--written]

``answers``: the original writes short answers itself, greedily, thinking on, so that the places where it ends its thinking and its turn are known (perplexity did not show
the doubled </think> and the cut answers of qwen3.8-27b's IQ4_XS build; these places did).
``read``: the second half of every 512-token chunk, as llama-perplexity scores it, and every written position of the answers. With --save-ref the arm is the reference and its
log-probabilities are kept in DIR (about 6 GB for MiMo's 26 chunks); without it they are what the arm is compared with. Written a position: the text, the chunk, both
negative log-likelihoods, KLD(reference || arm), both first choices, the probability of each end token.

--written: every sequence alone and as a served turn is: what comes before its first scored position in micro-batches, as a prompt is read, then a token a pass, as an answer is
written. What a routing lean favours is what the tokens before left at hand, so a lean is priced in this shape (bench.py lean:L), against a reference read the same way.
--slots 0: the caller's environment says where the experts are (a model in tiers).
--placement: ouro's model options for the cards, as JSON (bench.py gives the config's); without it, all layers under tensor split. The loader's environment comes from the caller, which sets no lean. --cpu: no card, for a rehearsal on a small MoE.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "llmvp"))

from ouro_llama import _lib  # noqa: E402
from ouro_llama.core import Batch, Context, Model  # noqa: E402

CHUNK = 512
QUESTIONS = (
    "What is 17 times 23?",
    "Name the three most common rock-forming minerals of granite.",
    "Write a Python one-liner that reverses the words of a sentence.",
    "Is 2027 a prime number? Answer yes or no with one reason.",
    "Translate into French: The river is cold in winter.",
    "Which band of calcite's Raman spectrum is the strongest?",
    "Give the capital of Australia and its population, roughly.",
    "A train leaves at 14:35 and arrives at 17:10. How long is the trip?",
    "Write a haiku about rust.",
    "What does HTTP status 409 mean?",
    "Sort these numbers in ascending order: 9, -3, 14, 0, 7.",
    "Who wrote The Old Man and the Sea, and in which year did it appear?",
)


def load(a, seqs: int, ub: int) -> tuple:
    _lib.load(a.bundle)
    cards = {"n_gpu_layers": 0} if a.cpu else {"moe_stream_direct": True, **json.loads(a.placement)}  # fmt: skip
    slots = {"moe_stream_slots": a.slots} if a.slots else {}
    m = Model(a.model, {"moe_stream": True, "moe_stream_io_threads": a.io_threads, **slots, **cards})  # fmt: skip
    how = {"n_threads": a.threads, "n_threads_batch": a.threads} if a.cpu else {"flash_attn": "on"}  # fmt: skip
    c = Context(m, {"n_ctx": max(2048, ub), "n_batch": ub, "n_ubatch": ub, "n_seq_max": seqs, "kv_unified": True, "swa_full": False, **how})  # fmt: skip
    return m, c


def one_token(m, text: str) -> int:
    ids = m.tokenize(text.encode(), add_special=False, parse_special=True)
    if len(ids) != 1:
        sys.exit(f"{text!r} is not one token of this model: {ids}")
    return int(ids[0])


def cmd_answers(a) -> None:
    m, c = load(a, 1, CHUNK)
    batch = Batch(CHUNK, 0, 1)
    questions = a.questions.read_text().splitlines() if a.questions else QUESTIONS

    def last(ids: list, start: int) -> int:
        """Decode ids from position start on; the first choice after the last one."""
        for i in range(0, len(ids), CHUNK):
            part = ids[i : i + CHUNK]
            batch.reset()
            for j, t in enumerate(part):
                batch.add_token(int(t), start + i + j, [0], i + j == len(ids) - 1)
            if (rc := c.decode(batch)) != 0:
                sys.exit(f"decode: {rc}")
        return int(np.argmax(c.logits_ith(len(part) - 1)))

    turns = []
    for q in filter(None, questions):
        c.memory_clear()
        asked = a.template.replace("{}", q).encode()
        prompt = list(m.tokenize(asked, add_special=False, parse_special=True))
        got = [last(prompt, 0)]
        while len(got) < a.most and not m.token_is_eog(got[-1]):
            got.append(last([got[-1]], len(prompt) + len(got) - 1))
        text = m.detokenize(got, special=True).decode("utf-8", errors="replace")
        turns.append({"ask": q, "prompt": prompt, "ids": got, "ended": m.token_is_eog(got[-1]), "text": text})  # fmt: skip
        print(f"{q[:50]!r}: {len(got)} tokens, ended {turns[-1]['ended']}", flush=True)
    ends = {name: one_token(m, name) for name in a.ends}
    a.out.write_text(json.dumps({"ends": ends, "turns": turns}, indent=1, ensure_ascii=False))  # fmt: skip


def groups_of(seqs: list, ub: int, written: bool) -> list:
    """Which sequences are read together: chunks as many as the micro-batch holds (four at most), an answer alone;
    each alone where they are read as written."""
    if written:
        return [[i] for i in range(len(seqs))]
    out, i = [], 0
    while i < len(seqs):
        n = 1
        while seqs[i][0] != "answers" and n < min(max(1, ub // CHUNK), 4) and i + n < len(seqs) and seqs[i + n][0] != "answers":  # fmt: skip
            n += 1
        out.append(list(range(i, i + n)))
        i += n
    return out


def passes(seqs: list, group: list, ub: int, written: bool) -> list:
    """The micro-batches a group is read in, each a list of (sequence, position, token). Written: the sequence's tokens up
    to its first scored position as a prompt, whose last row chooses the first token, then one a pass up to the last
    position that is scored."""
    tokens = [(s, p, t) for s in group for p, t in enumerate(seqs[s][1])]
    if not written:
        return [tokens[lo : lo + ub] for lo in range(0, len(tokens), ub)]
    (s,) = group
    first = seqs[s][2]
    prompt = tokens[: first + 1]
    return [prompt[lo : lo + ub] for lo in range(0, len(prompt), ub)] + [[x] for x in tokens[first + 1 : -1]]  # fmt: skip


def cmd_read(a) -> None:
    t0 = time.monotonic()
    m, c = load(a, 4, a.ub)
    load_s = time.monotonic() - t0
    answers = json.loads(a.answers.read_text())
    ends = list(answers["ends"].values())
    seqs = [(x["text"], x["ids"], CHUNK // 2) for x in json.loads(a.texts.read_text())]
    seqs += [("answers", t["prompt"] + t["ids"], len(t["prompt"]) - 1) for t in answers["turns"]]  # fmt: skip
    rows = [(s, p) for s, (_, ids, first) in enumerate(seqs) for p in range(first, len(ids) - 1)]  # fmt: skip
    at = {r: i for i, r in enumerate(rows)}
    n_vocab = m.n_vocab() if callable(m.n_vocab) else m.n_vocab
    a.ref.mkdir(parents=True, exist_ok=True)
    kept, key = a.ref / "logprobs.f32", json.dumps([n_vocab, seqs])
    if a.save_ref:
        ref = np.memmap(kept, np.float32, "w+", shape=(len(rows), n_vocab))
        (a.ref / "text.json").write_text(key)
    else:
        if (a.ref / "text.json").read_text() != key:
            sys.exit(f"{a.ref}: the reference was taken on another text")
        ref = np.memmap(kept, np.float32, "r", shape=(len(rows), n_vocab))
    nll_ref, nll, kld = (np.zeros(len(rows)) for _ in range(3))
    top_ref, top, following = (np.zeros(len(rows), np.int32) for _ in range(3))
    p_end = np.zeros((len(rows), len(ends)))

    def one(i: int, logits: np.ndarray) -> None:
        q = logits.astype(np.float32)
        s, p = rows[i]
        following[i] = nxt = seqs[s][1][p + 1]
        most = q.max()
        q = q - (most + np.log(np.exp((q - most).astype(np.float64)).sum()))
        if a.save_ref:
            ref[i] = q
        r = np.asarray(ref[i])
        nll_ref[i], nll[i] = -r[nxt], -q[nxt]
        kld[i] = (np.exp(r.astype(np.float64)) * (r.astype(np.float64) - q)).sum()
        top_ref[i], top[i] = r.argmax(), q.argmax()
        p_end[i] = np.exp(q[ends])

    batch, read, spent = Batch(a.ub, 0, 4), 0, 0.0
    with ThreadPoolExecutor(a.threads) as pool:
        for group in groups_of(seqs, a.ub, a.written):
            c.memory_clear()
            for part in passes(seqs, group, a.ub, a.written):
                batch.reset()
                want = []
                for j, (s, p, t) in enumerate(part):
                    batch.add_token(int(t), p, [s - group[0]], (s, p) in at)
                    if (s, p) in at:
                        want.append((j, at[s, p]))
                t1 = time.monotonic()
                if (rc := c.decode(batch)) != 0:
                    sys.exit(f"decode: {rc}")
                if want:
                    c.logits_ith(want[0][0])  # the pass is over
                spent += time.monotonic() - t1
                read += len(part)
                list(pool.map(lambda x: one(x[1], c.logits_ith(x[0])), want))
    names = np.array([seqs[s][0] for s, _ in rows])
    meta = {"model": a.model, "ub": a.ub, "slots": a.slots, "written": a.written, "load_s": round(load_s, 1), "read_tok_s": round(read / spent, 1)}  # fmt: skip
    np.savez(
        a.out, group=names, seq=np.array([s for s, _ in rows]), nll_ref=nll_ref, nll=nll, kld=kld, top_ref=top_ref, top=top,
        next=following, p_end=p_end, ends=np.array(ends), end_names=np.array(list(answers["ends"])), meta=json.dumps(meta),
    )  # fmt: skip
    ppl = {str(n): round(float(np.exp(nll[names == n].mean())), 4) for n in dict.fromkeys(names)}  # fmt: skip
    print(json.dumps({**meta, "tokens": read, "perplexity": ppl, "kld": float(kld.mean())}), flush=True)  # fmt: skip
    if a.save_ref:
        ref.flush()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="what", required=True)
    for name in ("answers", "read"):
        s = sub.add_parser(name)
        s.add_argument("--model", required=True)
        s.add_argument("--bundle", required=True)
        s.add_argument("--out", type=Path, required=True)
        s.add_argument("--slots", type=int, default=12)
        s.add_argument("--io-threads", type=int, default=8)
        s.add_argument("--threads", type=int, default=12)
        s.add_argument("--cpu", action="store_true")
        s.add_argument("--placement", default='{"n_gpu_layers": 99, "split_mode": "tensor", "tensor_split": [1.0, 1.0]}')  # fmt: skip
        if name == "answers":
            s.add_argument("--questions", type=Path, help="one a line")
            s.add_argument("--most", type=int, default=600, help="tokens an answer")
            s.add_argument("--template", default="<|im_start|>user\n{}<|im_end|><|im_start|>assistant\n")  # fmt: skip
            s.add_argument("--ends", nargs="+", default=["</think>", "<|im_end|>"])
        else:
            s.add_argument("--texts", type=Path, required=True)
            s.add_argument("--answers", type=Path, required=True)
            s.add_argument("--ref", type=Path, required=True)
            s.add_argument("--save-ref", action="store_true")
            s.add_argument("--ub", type=int, default=2048)
            s.add_argument("--written", action="store_true", help="each sequence as a served turn: a prompt, then a token a pass")  # fmt: skip
    a = ap.parse_args()
    {"answers": cmd_answers, "read": cmd_read}[a.what](a)
    sys.stdout.flush()
    os._exit(0)  # the loader's threads and 96 GiB: the process's end gives them back


if __name__ == "__main__":
    main()
