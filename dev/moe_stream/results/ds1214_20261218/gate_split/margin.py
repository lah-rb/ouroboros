"""DeepSeek-V4.1-Flash-1214: the stream gate's plain arm read "DIFFERENT" (the tool: "a) epidote b) olivine", ouro:
"a) olivine b) epidote"). Is it a near tie? Decode the gate's prompt through ouro (the gate's own loader, its
environment and options), then walk the TOOL's text token by token, teacher-forced, printing ouro's top three logits
and the margin at each position.   python margin.py <env: gate|config> [n]"""
import json, os, sys, time
from pathlib import Path
LLMVP = Path("/home/lah-rb/Repos/ouroboros/llmvp"); sys.path.insert(0, str(LLMVP)); sys.path.insert(0, str(LLMVP / "onboarding"))
import numpy as np
import stream_gate as g

which, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 14
M = "/mnt/rockolmo2/deepseek-v4.1-flash-1214/split-bf16engram/DeepSeek-V4.1-Flash-1214-UD-Q8_K_XL-00001-of-00009.gguf"
a = g.build_parser().parse_args(["--which", "ouro", "--model", M, "--packed", "/mnt/stream/deepseek-v4.1-flash-1214-pack3"])
a = g.resolve(a)
if which == "config":   # the model's own serving environment (no read-ahead: deepseek41 has no lookahead router)
    from core.config import load_named_config
    cfg = load_named_config("deepseek-v4.1-flash-1214")
    a.env = dict(cfg.model.ouro_env); a.slots = int(cfg.model.moe_stream_slots)
print("env keys:", sorted(k.replace("LLAMA_MOE_STREAM_", "") for k in a.env), "| slots", a.slots, "| ub", a.ub, "| ctx", a.ctx, flush=True)
os.environ.update(a.env)
from ouro_llama import _lib
from ouro_llama.core import Batch, Context, Model
_lib.load(a.bundle)
mo, co = g.ouro_options(a)
m = Model(str(a.model), mo); c = Context(m, co)
toks = m.tokenize(g.PROMPT.encode(), add_special=True, parse_special=False)
ref_text = json.load(open("/home/lah-rb/tmp/ds41_1214_20261218/gpu/stream_gate.json"))["ref"]
ref_text = eval(ref_text)["text"] if isinstance(ref_text, str) else ref_text["text"]
ref_text = ref_text.split(" [end of text]")[0]
forced = m.tokenize(ref_text.encode(), add_special=False, parse_special=False)
b = Batch(max(512, len(toks) + 1), 0, 1); b.reset()
for i, t in enumerate(toks): b.add_token(t, i, [0], i == len(toks) - 1)
assert c.decode(b) == 0
pos = len(toks); piece = lambda t: m.detokenize([int(t)]).decode("utf-8", "replace")
for k in range(min(n, len(forced))):
    lg = np.array(c.logits_ith(-1), dtype=np.float64); top = np.argsort(lg)[::-1][:3]
    ft = forced[k]
    print(f"pos {k:>2}: tool {piece(ft)!r:<12} ouro top {piece(top[0])!r:<12} {lg[top[0]]:.3f} | 2nd {piece(top[1])!r:<12} {lg[top[1]]:.3f} | margin {lg[top[0]] - lg[top[1]]:.3f} | tool's token under top by {lg[top[0]] - lg[ft]:.3f}", flush=True)
    b.reset(); b.add_token(ft, pos, [0], True); pos += 1
    assert c.decode(b) == 0
