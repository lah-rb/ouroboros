"""DeepSeek-V4.1-Flash-1214, the stream gate's DIFFERENT: does a batched read part the tool and ouro WITHOUT waves?
A prompt of at most 5 tokens needs at most 30 experts a layer, which 31 slots hold: one micro-batch, no wave.
    python short_prompts.py <prompt>      (one prompt a process: tool, then ouro, 24 tokens greedy)"""
import os, sys
from pathlib import Path
LLMVP = Path("/home/lah-rb/Repos/ouroboros/llmvp"); sys.path.insert(0, str(LLMVP)); sys.path.insert(0, str(LLMVP / "onboarding"))
import numpy as np
import stream_gate as g

g.PROMPT = sys.argv[1]
M = "/mnt/rockolmo2/deepseek-v4.1-flash-1214/split-bf16engram/DeepSeek-V4.1-Flash-1214-UD-Q8_K_XL-00001-of-00009.gguf"
a = g.resolve(g.build_parser().parse_args(["--which", "both", "--model", M, "--packed", "/mnt/stream/deepseek-v4.1-flash-1214-pack3",
                                           "--ub", "512", "--n", "24", "--slots", sys.argv[2] if len(sys.argv) > 2 else "31"]))
for key in [e for e in a.env if "PREFETCH" in e or "HINT" in e]: a.env.pop(key)
a.env["LLAMA_MOE_STREAM_STATS_AT_EXIT"] = "1"
r = g.ref(a)
tool = r.get("text", "").replace("\n", " ⏎ ")
os.environ.update(a.env)
from ouro_llama import _lib
from ouro_llama.core import Batch, Context, Model
bundle = _lib.load(a.bundle)
got = []
bundle.set_log(lambda level, text: got.append(text))
mo, co = g.ouro_options(a)
m = Model(str(a.model), mo); c = Context(m, co)
toks = m.tokenize(g.PROMPT.encode(), add_special=True, parse_special=False)
b = Batch(512, 0, 1); b.reset()
for i, t in enumerate(toks): b.add_token(t, i, [0], i == len(toks) - 1)
assert c.decode(b) == 0
lg = np.array(c.logits_ith(-1), dtype=np.float64); order = np.argsort(lg)[::-1]
out, p = [], len(toks)
for _ in range(24):
    t = int(np.argmax(c.logits_ith(-1)))
    if m.token_is_eog(t): break
    out.append(t); b.reset(); b.add_token(t, p, [0], True); p += 1
    assert c.decode(b) == 0
ours = m.detokenize(out).decode("utf-8", "replace").replace("\n", " ⏎ ")
c.close(); m.close()
waves = [l.strip() for l in "".join(got).splitlines() if "moe stream: waves" in l or "moe stream: remap calls" in l]
norm = lambda x: x.replace(" [end of text]", "").replace("⏎", "").strip()
same = norm(tool).startswith(norm(ours)) or norm(ours).startswith(norm(tool))
print(f"RESULT {a.slots} slots {g.PROMPT!r} ({len(toks)} tokens) | {'SAME' if same else 'PART'} | top margin after the prompt {lg[order[0]] - lg[order[1]]:.3f} | ouro {' / '.join(w.split('moe stream: ')[-1][:60] for w in waves) if waves else 'no statistics line'}\n   tool {tool[:110]!r}\n   ouro {ours[:110]!r}", flush=True)
