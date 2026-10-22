import json, os, sys, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
M = os.path.expanduser("~/models")
MODELS = {"main": f"{M}/OLMo-2-0425-1B", "s2i3-17000": f"{M}/OLMo-2-0425-1B-s2i3-step17000",
          "p24b (17000 + finish)": f"{M}/rock-olmo/p24b-c6-fin1-s0a/final_fp32"}
P = json.load(open(sys.argv[1]))["prompts"]
KEYS = {"md_guide": 400, "md_checklist": 160, "sky": 120, "code": 100}
tok = AutoTokenizer.from_pretrained(f"{M}/OLMo-2-0425-1B")
def rep(text):
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    toks = text.split()
    bi = list(zip(toks, toks[1:]))
    return (1 - len(set(lines)) / max(1, len(lines))), (len(set(bi)) / max(1, len(bi)))
out = {}
for name, path in MODELS.items():
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).to("cuda:0").eval()
    for key, n in KEYS.items():
        ids = tok(P[key], return_tensors="pt").to("cuda:0")
        for seed in (1, 2, 3):
            torch.manual_seed(seed)
            with torch.no_grad():
                g = model.generate(**ids, max_new_tokens=n, do_sample=True, temperature=0.7, top_p=0.9, pad_token_id=tok.eos_token_id)
            t = tok.decode(g[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
            out.setdefault(key, {}).setdefault(name, []).append({"seed": seed, "text": t, "dup_lines": rep(t)[0], "distinct2": rep(t)[1]})
    del model; torch.cuda.empty_cache()
json.dump(out, open(sys.argv[2], "w"), indent=1, ensure_ascii=False)
for key in KEYS:
    print(key, {m: (round(sum(x["dup_lines"] for x in v)/3, 2), round(sum(x["distinct2"] for x in v)/3, 2)) for m, v in out[key].items()})
