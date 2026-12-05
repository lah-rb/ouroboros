#!/usr/bin/env python3
"""Does a family's cached HEAD carry its thinking switch, or only its depth?

The question behind the head-swap stand-down (dev/effort_line/QUESTIONS.md A6;
llama_cpp_backend._reasoning_gate_family). A session's head is installed once
(turn 0) and only replaced by a mid-session splice; each TURN's generation
prompt (the gate) is rendered fresh. If a family's off point puts a head in
place that cannot think, a later turn whose gate opens still gets no thinking
(gemma, 2026-08-21: 0 CoT in 117 calls). If the head only sets depth, any head
is safe and standing down only loses per-turn depth.

Arms cross the head at one effort with the gate at another, rendered by
LLMVP's own renderer (the bytes production sends), and run raw through
llama.cpp's llama-completion. The decisive arm is HEAD at the off point with
the GATE open.

    cd llmvp && uv run python ../dev/effort_line/head_switch_probe.py gemma12b
    cd llmvp && uv run python ../dev/effort_line/head_switch_probe.py qwen38

Writes dev/effort_line/head_switch_probe/<model>.jsonl (one row per run) and
prints a summary per arm. Expectations are pre-registered in MODELS below and
never gate anything.
"""

from __future__ import annotations

import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import time

HERE = pathlib.Path(__file__).resolve().parent
LLMVP = HERE.parent.parent / "llmvp"
sys.path.insert(0, str(LLMVP))

from formats.registry import get_renderer  # noqa: E402

BIN = pathlib.Path.home() / "build/moe_stream_ds41/llama.cpp/build/bin/llama-completion"
OUT = HERE / "head_switch_probe"

PERSONA = "Answer the user's question."
TASKS = [
    "A train travels 240 km in 3 hours, then 180 km in 2 hours. What is its "
    "average speed for the whole journey? Answer with the number.",
    "A farmer has 17 sheep. All but 9 run away. Then he buys twice as many as "
    "remain. How many sheep does he have now?",
    "How many positive integers less than 100 are divisible by 3 or by 5, but "
    "not by both?",
    "If 3 painters paint 3 walls in 3 hours, how many painters are needed to "
    "paint 12 walls in 6 hours?",
]

MODELS = {
    "gemma12b": dict(
        family="gemma",
        gguf=pathlib.Path.home()
        / "models/gemma-4-12b-it-qat/gemma-4-12b-it-qat-q4_0.gguf",
        sampling=["--temp", "1.0", "--top-p", "0.95", "--top-k", "64", "--min-p", "0"],
        thought_open="<|channel>thought",
        thought_close="<channel|>",
        prompt_opens_thought=False,  # gemma never prefills the opener
        # (head effort, gate effort, pre-registered expectation)
        arms=[
            (100, 100, "control: thinks"),
            (100, 0, "the stand-down's off turn: answers without thinking"),
            (0, 100, "DECISIVE: off head under an open gate. 07-22 (31B, Mac): no thinking"),
            (0, 0, "head-swap's off turn: no thinking"),
        ],
    ),
    "qwen38": dict(
        family="qwen38",
        gguf=pathlib.Path.home()
        / "models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-IQ4_XS.gguf",
        sampling=["--temp", "0.7", "--top-p", "0.95", "--top-k", "20", "--min-p", "0"],
        thought_open="<think>",
        thought_close="</think>",
        prompt_opens_thought=True,  # an open gate prefills "<think>\n"
        arms=[
            (100, 100, "control: thinks long (xhigh sentence)"),
            (10, 100, "thinks, shorter (low sentence)"),
            (0, 100, "DECISIVE: no sentence under an open gate. Expect: thinks (depth only)"),
            (100, 0, "xhigh head, closed gate: no thinking"),
            (0, 0, "no thinking"),
        ],
    ),
}

# The operator's follow-up (2026-12-04): option (b) keeps a THINKING head on an
# off turn and lets the gate close it. Qwen3.8's trained off form drops the
# effort sentence, so (b) serves an untrained pairing: xhigh sentence + the
# pre-closed block. Does the model then reason in the ANSWER instead? Arms are
# all gate-closed except one open reference; the row records the answer text,
# its length, reasoning markers in it, and correctness.
TASKS_CLOSED = TASKS + [
    "A staircase has 12 steps. You can climb 1, 2, or 3 steps at a time, but you "
    "may never take two 3-step climbs in a row. How many distinct ways are there "
    "to climb the staircase? Give the final number.",
    "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the "
    "ball. How much does the ball cost, in cents?",
    "What is the sum of all two-digit positive integers whose digits add up to 9?",
    "A clock shows 3:15. What is the angle, in degrees, between the hour hand "
    "and the minute hand?",
]
ANSWERS_CLOSED = ["84", "27", "40", "6", "821", "5", "486", "7.5"]  # staircase recomputed: 821
MODELS["qwen38_closed"] = dict(
    MODELS["qwen38"],
    tasks=TASKS_CLOSED,
    answers=ANSWERS_CLOSED,
    arms=[
        (0, 0, "trained off form (no sentence): the baseline answer"),
        (10, 0, "low sentence, gate closed: (b)'s off turn after a low turn"),
        (100, 0, "xhigh sentence, gate closed: (b)'s off turn after an xhigh turn. Concern: reasoning spills into the answer"),
        (100, 100, "reference: xhigh, gate open (answer after </think>)"),
    ],
)

# Phrases a model uses when it deliberates in the open (counted in the ANSWER).
SPILL = re.compile(
    r"\b(?:wait|hmm|let me (?:re-?check|double[- ]check|verify|reconsider|think)|"
    r"alternatively|on second thought|let's (?:re-?check|double[- ]check|verify))\b"
    r"|\bactually,",
    re.I,
)


def answer_of(spec: dict, prompt: str, out: str) -> str:
    """The visible answer: everything after the think block (or all of it)."""
    c = spec["thought_close"]
    out = out.replace("[end of text]", "")
    if prompt.rstrip().endswith(c):
        return out.strip()
    return out.split(c, 1)[1].strip() if c in out else ""


def correct_of(answer: str, expected: str) -> bool:
    """The expected number appears as a number in the answer's last 300 chars."""
    tail = answer[-300:].replace(",", "")
    return re.search(rf"(?<![\d.]){re.escape(expected)}(?![\d]|\.\d)", tail) is not None


def render(fam: str, head_effort: int, gate_effort: int, task: str) -> str:
    r = get_renderer(fam)
    text = (
        r.render_system(persona=PERSONA, effort=head_effort)
        + r.render_user(task)
        + r.render_generation_prompt(gate_effort)
    )
    # llama-completion adds the vocab's BOS itself
    if text.startswith("<bos>"):
        text = text[len("<bos>") :]
    return text


def thought_of(spec: dict, prompt: str, out: str) -> tuple[bool, int, bool]:
    """(thought, thought_chars, closed) for one generation.

    llama-completion sometimes does not print the FIRST generated token, so a
    gemma channel opener can be missing from ``out`` (it then reads
    "thought\\n...<channel|>answer"). Thinking is therefore read from the CLOSE
    tag: text before it (minus any opener and the channel label) is thought.
    """
    o, c = spec["thought_open"], spec["thought_close"]
    if spec["prompt_opens_thought"] and prompt.rstrip().endswith(o):
        # generation starts inside the think block
        body, closed = (out.split(c, 1)[0], True) if c in out else (out, False)
        return (len(body.strip()) > 0, len(body.strip()), closed)
    tok, label = o.split(">", 1)  # "<|channel" + ">", "thought"
    tok += ">"
    if prompt.rstrip().endswith(c):
        # gate closed in the prompt: thinking only if the model re-opens
        if o not in out:
            return (False, 0, True)
        rest = out.split(o, 1)[1]
        body = rest.split(c, 1)[0].strip()
        return (len(body) > 0, len(body), c in rest)
    # gate open, no prefill (gemma): [opener] label thought [close] answer.
    # The opener may be missing (the first token unprinted) or doubled.
    text = out.strip()
    while text.startswith(tok):
        text = text[len(tok) :].lstrip()
    if not text.startswith(label):
        # an empty channel ("<channel|>answer") or a direct answer
        return (False, 0, True)
    text = text[len(label) :]
    closed = c in text
    body = (text.split(c, 1)[0] if closed else text).strip()
    return (len(body) > 0, len(body), closed)


def run(model: str, n_predict: int, seeds: list[int], device: str, arms: str = "") -> None:
    spec = MODELS[model]
    tasks = spec.get("tasks", TASKS)
    answers = spec.get("answers")
    OUT.mkdir(exist_ok=True)
    path = OUT / f"{model}.jsonl"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=device)
    rows = []
    pick = {tuple(int(x) for x in a.split("/")) for a in arms.split(",") if a}
    for head, gate, expect in spec["arms"]:
        if pick and (head, gate) not in pick:
            continue
        for ti, task in enumerate(tasks):
            for seed in seeds:
                prompt = render(spec["family"], head, gate, task)
                with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
                    f.write(prompt)
                    pfile = f.name
                cmd = [
                    str(BIN), "-m", str(spec["gguf"]), "-f", pfile,
                    "-n", str(n_predict), "-c", "8192", "-ngl", "99", "-fa", "on",
                    "-s", str(seed), "-no-cnv", "--special", "--no-display-prompt",
                    "--no-warmup", *spec["sampling"],
                ]  # fmt: skip
                t0 = time.time()
                p = subprocess.run(cmd, capture_output=True, text=True, env=env)
                os.unlink(pfile)
                out = p.stdout
                thought, chars, closed = thought_of(spec, prompt, out)
                ans = answer_of(spec, prompt, out)
                extra = {}
                if answers:
                    extra = dict(
                        answer_chars=len(ans), spill=len(SPILL.findall(ans)),
                        correct=correct_of(ans, answers[ti]),
                    )  # fmt: skip
                row = dict(
                    model=model, head=head, gate=gate, task=ti, seed=seed,
                    rc=p.returncode, thought=thought, thought_chars=chars,
                    thought_closed=closed, out_chars=len(out),
                    secs=round(time.time() - t0, 1), expect=expect,
                    prompt_tail=prompt[-120:], out=out,
                    stderr_tail=p.stderr[-300:] if p.returncode else "", **extra,
                )  # fmt: skip
                rows.append(row)
                with path.open("a") as fh:
                    fh.write(json.dumps(row) + "\n")
                print(
                    f"head {head:3d} gate {gate:3d} task {ti} seed {seed}: "
                    f"thought={thought!s:5s} chars={chars:5d} closed={closed!s:5s} "
                    f"rc={p.returncode} {row['secs']}s {extra}",
                    flush=True,
                )
    print("\n=== summary (thought runs / runs, mean thought chars) ===")
    for head, gate, expect in spec["arms"]:
        arm = [r for r in rows if r["head"] == head and r["gate"] == gate]
        if not arm:
            continue
        n = sum(r["thought"] for r in arm)
        mean = sum(r["thought_chars"] for r in arm) / len(arm)
        line = f"head {head:3d} gate {gate:3d}: {n}/{len(arm)}  {mean:7.0f}"
        if answers:
            line += (
                f"  answer chars {sum(r['answer_chars'] for r in arm) / len(arm):6.0f}"
                f"  spill {sum(r['spill'] for r in arm)}"
                f"  correct {sum(r['correct'] for r in arm)}/{len(arm)}"
            )
        print(f"{line}   [{expect}]")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=sorted(MODELS))
    ap.add_argument("--n-predict", type=int, default=2048)
    ap.add_argument("--seeds", default="1,2")
    ap.add_argument("--device", default="1")
    ap.add_argument("--arms", default="", help="head/gate pairs to run, e.g. 0/0,10/0")
    a = ap.parse_args()
    run(a.model, a.n_predict, [int(s) for s in a.seeds.split(",")], a.device, a.arms)
