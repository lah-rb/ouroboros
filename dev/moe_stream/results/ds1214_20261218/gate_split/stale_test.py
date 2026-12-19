"""DeepSeek-V4.1-Flash-1214, the stream gate's DIFFERENT: does a batched read depend on what the process's memory
held before? The tool and ouro part on ONE prompt (the gate's, 30 tokens in one micro-batch) and agree on fourteen
others, each reproducing itself: the signature of a read of memory nobody wrote.
One process, 31 slots, the gate's prompt as one batch, logits after the prompt:
  A1  a fresh context                      (cold slots)
  A2  the same context, cache cleared      (warm slots)
  A3  again                                (warm slots; A2 == A3 says the slots have settled)
  B1  context A freed, a new context       (warm slots, memory A has just given back)
  B2  the same, cache cleared
  C1  a third context after a DIFFERENT prompt was read and its context freed
A3 == B1 == B2 if nothing stale is read. Prints the top logit and the largest |dlogit| against A3."""
import os, sys
from pathlib import Path
LLMVP = Path("/home/lah-rb/Repos/ouroboros/llmvp"); sys.path.insert(0, str(LLMVP)); sys.path.insert(0, str(LLMVP / "onboarding"))
import numpy as np
import stream_gate as g

slots = sys.argv[1] if len(sys.argv) > 1 else "31"
M = "/mnt/rockolmo2/deepseek-v4.1-flash-1214/split-bf16engram/DeepSeek-V4.1-Flash-1214-UD-Q8_K_XL-00001-of-00009.gguf"
a = g.resolve(g.build_parser().parse_args(["--which", "both", "--model", M, "--packed", "/mnt/stream/deepseek-v4.1-flash-1214-pack3",
                                           "--ub", "512", "--n", "1", "--slots", slots]))
for key in [e for e in a.env if "PREFETCH" in e or "HINT" in e]: a.env.pop(key)
os.environ.update(a.env)
from ouro_llama import _lib
from ouro_llama.core import Batch, Context, Model
_lib.load(a.bundle)
mo, co = g.ouro_options(a)
m = Model(str(a.model), mo)
toks = m.tokenize(g.PROMPT.encode(), add_special=True, parse_special=False)
other = m.tokenize(b"A farmer has chickens and rabbits in a pen. Altogether there are thirty five heads and ninety four legs. To find the number of rabbits, we first note that", add_special=True, parse_special=False)
b = Batch(512, 0, 1)

def read(c, tokens):
    b.reset()
    for i, t in enumerate(tokens): b.add_token(t, i, [0], i == len(tokens) - 1)
    assert c.decode(b) == 0
    return np.array(c.logits_ith(-1), dtype=np.float64)

rows = {}
c = Context(m, co)
rows["A1 fresh context, cold slots"] = read(c, toks)
c.memory_clear(True); rows["A2 same context, cleared"] = read(c, toks)
c.memory_clear(True); rows["A3 same context, cleared again"] = read(c, toks)
c.close()
c = Context(m, co)
rows["B1 new context after A was freed"] = read(c, toks)
c.memory_clear(True); rows["B2 same context, cleared"] = read(c, toks)
c.memory_clear(True); read(c, other)
c.close()
c = Context(m, co)
rows["C1 new context after another prompt"] = read(c, toks)
c.memory_clear(True); rows["C2 same context, cleared"] = read(c, toks)
ref = rows["A3 same context, cleared again"]
print(f"{slots} slots, the gate's prompt ({len(toks)} tokens) in one batch")
for k, v in rows.items():
    top = int(np.argmax(v)); d = np.abs(v - ref)
    print(f"RESULT {k:<38} top {v[top]:.4f} ({m.detokenize([top]).decode('utf-8', 'replace')!r}) | max |dlogit| vs A3 {d.max():.5f} | bit-equal {bool((v == ref).all())}", flush=True)
