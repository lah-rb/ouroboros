"""DeepSeek-V4.1-Flash-1214, the stream gate's DIFFERENT: where do the tool and ouro part? One variant a process:
   python matrix_threads.py <label> <ub> [drop=KEY,KEY...] [set=KEY:VAL,...] [slots=N] [threads=N]   (ouro's CPU threads; the tool runs 8)
Runs the tree's llama-completion and then ouro on the gate's prompt under the same environment and prints both texts
and ouro's top logit after the prompt."""
import json, os, subprocess, sys, time
from pathlib import Path
LLMVP = Path("/home/lah-rb/Repos/ouroboros/llmvp"); sys.path.insert(0, str(LLMVP)); sys.path.insert(0, str(LLMVP / "onboarding"))
import numpy as np
import stream_gate as g

label, ub = sys.argv[1], sys.argv[2]
opts = dict(x.split("=", 1) for x in sys.argv[3:])
M = "/mnt/rockolmo2/deepseek-v4.1-flash-1214/split-bf16engram/DeepSeek-V4.1-Flash-1214-UD-Q8_K_XL-00001-of-00009.gguf"
argv = ["--which", "both", "--model", M, "--packed", "/mnt/stream/deepseek-v4.1-flash-1214-pack3", "--ub", ub, "--n", "12"]
if "slots" in opts: argv += ["--slots", opts["slots"]]
a = g.resolve(g.build_parser().parse_args(argv))
for k in filter(None, opts.get("drop", "").split(",")):
    for key in [e for e in a.env if k in e]: a.env.pop(key)
for kv in filter(None, opts.get("set", "").split(",")):
    k, v = kv.split(":"); a.env[k] = v
r = g.ref(a)
tool = r.get("text", "")[:60].replace("\n", " ")
os.environ.update(a.env)
from ouro_llama import _lib
from ouro_llama.core import Batch, Context, Model
_lib.load(a.bundle)
mo, co = g.ouro_options(a)
if 'threads' in opts: co.update(n_threads=int(opts['threads']), n_threads_batch=int(opts['threads']))
m = Model(str(a.model), mo); c = Context(m, co)
toks = m.tokenize(g.PROMPT.encode(), add_special=True, parse_special=False)
b = Batch(max(512, len(toks) + 1), 0, 1)
pos = 0
if int(ub) >= len(toks):
    b.reset()
    for i, t in enumerate(toks): b.add_token(t, i, [0], i == len(toks) - 1)
    assert c.decode(b) == 0
else:   # the binding does not split a batch: feed it as the tool does, ub tokens a decode
    for s in range(0, len(toks), int(ub)):
        b.reset()
        for i in range(s, min(len(toks), s + int(ub))): b.add_token(toks[i], i, [0], i == len(toks) - 1)
        assert c.decode(b) == 0
lg = np.array(c.logits_ith(-1), dtype=np.float64); top0 = float(lg.max())
out, p = [], len(toks)
for _ in range(12):
    t = int(np.argmax(c.logits_ith(-1)))
    if m.token_is_eog(t): break
    out.append(t); b.reset(); b.add_token(t, p, [0], True); p += 1
    assert c.decode(b) == 0
ours = m.detokenize(out).decode("utf-8", "replace")[:60].replace("\n", " ")
print(f"RESULT {label:<34} ub {ub:>3} slots {a.slots:>3} | tool {tool!r:<46} | ouro {ours!r:<46} | ouro top0 {top0:.3f} | {'SAME' if tool.strip().startswith(ours.strip()[:30]) else 'PART'}", flush=True)
