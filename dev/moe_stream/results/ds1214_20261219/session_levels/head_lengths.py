"""DeepSeek-V4.1-Flash-1214: the static head's token count at every effort 0-100 (the tokenizer alone, no weights,
no card). A level whose head has another length than the default's cannot go under a session's body: the body's
positions would not follow (HeadKept.UNEQUAL_LENGTH). Run from llmvp/ with CUDA_VISIBLE_DEVICES="".  argv: out.json"""
import json, logging, sys
from pathlib import Path

logging.disable(logging.CRITICAL)
from core import config as C
from preprocessing.builder import build_static_tokens

cfg = C.load_config(Path("configs/deepseek-v4.1-flash-1214/deepseek-v4.1-flash-1214.yaml"))
C.set_config(cfg)
heads = {at: build_static_tokens(cfg, effort=at) for at in range(0, 101)}
default = heads[int(cfg.model.default_effort)]
rows = {}
for at, h in heads.items():
    diff = [i for i, (x, y) in enumerate(zip(h, default)) if x != y]
    rows[at] = {"tokens": len(h), "first_changed": diff[0] if diff else None, "changed": len(diff)}
by_len = {}
for at, r in rows.items():
    by_len.setdefault(r["tokens"], []).append(at)
print("default effort", cfg.model.default_effort, "head tokens", len(default))
for n, ats in sorted(by_len.items()):
    print(f"  {n} tokens: efforts {ats[0]}..{ats[-1]} ({len(ats)} of them)" if ats == list(range(ats[0], ats[-1] + 1)) else f"  {n} tokens: efforts {ats}")
ch = sorted({r["first_changed"] for at, r in rows.items() if at and r["first_changed"] is not None})
print("first changed token position among 1-100:", ch[:6], "| most tokens changed:", max(r["changed"] for at, r in rows.items() if at))
json.dump({"default_effort": cfg.model.default_effort, "rows": rows}, open(sys.argv[1], "w"), indent=1)
