"""Pyrite formula -> name: token-level confidence (greedy top-5 per step, teacher-forced candidate scores)."""
import json, os, sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROMPT = '<|fim_prefix|><mineral species="<|fim_suffix|>" formula="Fe(S2)">\n</mineral><|fim_middle|>'
CANDS = ["Pyrite", "Marcasite", "Ferronordite-(Fe)", "Ferronordite-(Ce)", "Foitite", "Pyrrhotite", "Troilite"]
MODELS = [("p23 s1", "~/models/rock-olmo/p23-c7-xml2-s1/final_fp32"),
          ("p23 s2 budget arm", "~/models/rock-olmo/p23c-c7-xml2-s2/final_fp32"),
          ("p23 s2 anneal (demo)", "~/models/rock-olmo/p23c-c7-xml2-s2a/final_fp32"),
          ("v3l (p22l)", "~/models/rock-olmo/p22l-c6-xml1-s2")]
dev = "cuda:0"
tok = AutoTokenizer.from_pretrained(os.path.expanduser(MODELS[2][1]))
P = tok(PROMPT, add_special_tokens=False)["input_ids"]
out = {"prompt": PROMPT, "tokenization": {c: [tok.decode([t]) for t in tok(c + '"', add_special_tokens=False)["input_ids"]] for c in CANDS}, "models": {}}
for label, path in MODELS:
    m = AutoModelForCausalLM.from_pretrained(os.path.expanduser(path), dtype=torch.bfloat16).to(dev).eval()
    rec = {"greedy": [], "candidates": {}}
    ids = list(P)
    with torch.no_grad():
        for _ in range(12):  # greedy, with the top 5 at every step
            lp = torch.log_softmax(m(torch.tensor([ids], device=dev)).logits[0, -1].float(), -1)
            top = torch.topk(lp, 5)
            step = [(tok.decode([int(i)]), round(float(v.exp()), 4)) for v, i in zip(top.values, top.indices)]
            rec["greedy"].append(step)
            ids.append(int(top.indices[0]))
            if '"' in step[0][0]:
                break
        for c in CANDS:  # teacher-forced: every token of the candidate, then the closing quote
            full = tok(PROMPT + c + '"', add_special_tokens=False)["input_ids"]
            assert full[: len(P)] == P, "prompt tokens shift"
            lp = torch.log_softmax(m(torch.tensor([full], device=dev)).logits[0].float(), -1)
            steps = [(tok.decode([full[k]]), round(float(lp[k - 1, full[k]].exp()), 5)) for k in range(len(P), len(full))]
            rec["candidates"][c] = {"tokens": steps, "logp": round(float(sum(lp[k - 1, full[k]] for k in range(len(P), len(full)))), 3)}
    out["models"][label] = rec
    del m; torch.cuda.empty_cache()
json.dump(out, open(os.path.expanduser("~/tmp/pyrite_probe/trace.json"), "w"), ensure_ascii=False, indent=1)
print("tokenization:", json.dumps(out["tokenization"], ensure_ascii=False))
for label, rec in out["models"].items():
    print(f"\n== {label}")
    for k, step in enumerate(rec["greedy"]):
        print(f"  step {k}: " + "  ".join(f"{t!r} {p:.3f}" for t, p in step))
    for c, v in sorted(rec["candidates"].items(), key=lambda kv: -kv[1]["logp"]):
        print(f"  P({c}) = {pow(2.718281828, v['logp']):.2e} (logp {v['logp']:.2f}) | " + " ".join(f"{t!r}:{p:.3f}" for t, p in v["tokens"]))
