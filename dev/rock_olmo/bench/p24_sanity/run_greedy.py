import json, os, sys, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
M = os.path.expanduser("~/models")
MODELS = {"main": f"{M}/OLMo-2-0425-1B", "s2i3-17000": f"{M}/OLMo-2-0425-1B-s2i3-step17000",
          "p24b (17000 + finish)": f"{M}/rock-olmo/p24b-c6-fin1-s0a/final_fp32"}
PROMPTS = {
 "md_guide": ("# Getting Started: A Guide for New Coding Projects\n\nThis guide walks you through setting up a new software project, "
              "from choosing a folder layout to writing your first tests. Each section ends with a short checklist.\n\n## 1. Project Layout\n", 400),
 "md_table": ("Here is a table of minerals:\n\n| Mineral | Formula | Mohs hardness |\n|---|---|---|\n| Quartz | SiO2 | 7 |\n| Calcite | CaCO3 | 3 |\n"
              "| Diamond | C | 10 |\n| Gypsum | CaSO4·2H2O | 2 |\n\nQuestion: According to the table, which mineral is the softest, and which is the hardest?\nAnswer:", 60),
 "md_checklist": ("## Pull Request Review Checklist\n\nUse this checklist before approving any pull request:\n\n- [ ]", 160),
 "sky": ("Question: Why is the sky blue?\nAnswer:", 120),
 "photosynthesis": ("In simple terms, photosynthesis works like this:", 120),
 "math": ("Q: A train travels 180 km in 3 hours. What is its average speed in km/h? Explain your reasoning.\nA:", 80),
 "code": ('```python\ndef is_palindrome(s: str) -> bool:\n    """Return True if s reads the same forwards and backwards, ignoring case and spaces."""\n', 100),
}
tok = AutoTokenizer.from_pretrained(f"{M}/OLMo-2-0425-1B")
out = {}
for name, path in MODELS.items():
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).to("cuda:0").eval()
    for key, (prompt, n) in PROMPTS.items():
        ids = tok(prompt, return_tensors="pt").to("cuda:0")
        with torch.no_grad():
            g = model.generate(**ids, max_new_tokens=n, do_sample=False, repetition_penalty=1.1, pad_token_id=tok.eos_token_id)
        out.setdefault(key, {})[name] = tok.decode(g[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
    del model; torch.cuda.empty_cache()
json.dump({"prompts": {k: v[0] for k, v in PROMPTS.items()}, "out": out}, open(sys.argv[1], "w"), indent=1, ensure_ascii=False)
print("ok")
