"""DeepSeek-V4.1-Flash-1214, the stream gate's DIFFERENT: do the tree's llama-completion and ouro build the SAME
context? The perplexity gate checks the 14 `llama_context:` settings equal (onboarding/ppl_gate.py CTX_KEYS); the
stream gate never did. Prints both sides' settings and every line of the context / cache setup that differs.
    python ctx_lines.py [ub] [slots]"""
import os, re, subprocess, sys
from pathlib import Path
LLMVP = Path("/home/lah-rb/Repos/ouroboros/llmvp"); sys.path.insert(0, str(LLMVP)); sys.path.insert(0, str(LLMVP / "onboarding"))
import stream_gate as g
from ppl_gate import CTX_KEYS, CTX_RE

ub = sys.argv[1] if len(sys.argv) > 1 else "512"
slots = sys.argv[2] if len(sys.argv) > 2 else "16"
M = "/mnt/rockolmo2/deepseek-v4.1-flash-1214/split-bf16engram/DeepSeek-V4.1-Flash-1214-UD-Q8_K_XL-00001-of-00009.gguf"
a = g.resolve(g.build_parser().parse_args(["--which", "both", "--model", M, "--packed", "/mnt/stream/deepseek-v4.1-flash-1214-pack3",
                                           "--ub", ub, "--n", "1", "--slots", slots]))
KEEP = re.compile(r"llama_context|llama_kv_cache|dsv4|llama_memory|sched_reserve|graph_reserve|n_seq|n_stream|compute buffer|set_abort|warmup|n_outputs|moe stream:")
cmd = g.tool_cmd(a) + ["-lv", "4"]
r = subprocess.run(cmd, env=dict(os.environ, LD_LIBRARY_PATH=f"{a.bin_dir}:{os.environ.get('LD_LIBRARY_PATH', '')}", **a.env),
                   capture_output=True, text=True, errors="replace", timeout=1800)
tool_log = r.stderr
strip = lambda l: re.sub(r"^\d+\.\d+\.\d+\.\d+ [A-Z] ", "", l).strip()
tool_lines = [strip(l) for l in tool_log.splitlines() if KEEP.search(l)]
tool_ctx = dict(CTX_RE.findall(tool_log))
Path("/home/lah-rb/tmp/ds41_1214_20261218/gate2/ctx_tool4.log").write_text(tool_log)

os.environ.update(a.env)
os.environ["LLAMA_MOE_STREAM_STATS_AT_EXIT"] = "1"   # ouro: the statistics the tool prints with its perf
from ouro_llama import _lib
from ouro_llama.core import Batch, Context, Model
bundle = _lib.load(a.bundle)
got: list = []
buf = {"s": ""}
def on_log(level, text):
    buf["s"] += text
    while "\n" in buf["s"]:
        line, buf["s"] = buf["s"].split("\n", 1)
        got.append(line)
bundle.set_log(on_log)
mo, co = g.ouro_options(a)
m = Model(str(a.model), mo); c = Context(m, co)
toks = m.tokenize(g.PROMPT.encode(), add_special=True, parse_special=False)
b = Batch(max(512, len(toks) + 1), 0, 1); b.reset()
for i, t in enumerate(toks): b.add_token(t, i, [0], i == len(toks) - 1)
assert c.decode(b) == 0
c.close(); m.close()   # the loader prints its statistics when the model goes
ouro_log = "\n".join(got)
Path("/home/lah-rb/tmp/ds41_1214_20261218/gate2/ctx_ouro4.log").write_text(ouro_log)
ouro_lines = [strip(l) for l in got if KEEP.search(l)]
ouro_ctx = dict(CTX_RE.findall(ouro_log))
print(f"ub {ub} slots {slots}: the 14 context settings (tool | ouro)")
for k in CTX_KEYS:
    t, o = tool_ctx.get(k), ouro_ctx.get(k)
    print(f"  {k:<22} {str(t):>10} | {str(o):<10} {'' if t == o else '<-- DIFFERENT'}")
st, so = set(tool_lines), set(ouro_lines)
print(f"setup lines only the tool printed ({len(st - so)}):")
for l in [l for l in tool_lines if l not in so][:40]: print("   T", l[:230])
print(f"setup lines only ouro printed ({len(so - st)}):")
for l in [l for l in ouro_lines if l not in st][:40]: print("   O", l[:230])

print("the loader's statistics for the prompt decode (tool | ouro):")
tl = [l for l in tool_lines if "moe stream:" in l]
ol = [l for l in ouro_lines if "moe stream:" in l]
for i in range(max(len(tl), len(ol))):
    t = tl[i] if i < len(tl) else ""; o = ol[i] if i < len(ol) else ""
    print("   T", t[:200]); print("   O", o[:200]); print("     ", "same" if re.sub(r"[0-9.]+ ms", "", t) == re.sub(r"[0-9.]+ ms", "", o) else "<-- DIFFERENT")
