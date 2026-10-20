"""Pyrite, part 2: candidate scores ending in EOS, formula notations, beam search."""
import os, json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
EOS = 100257
NOTATIONS = ["Fe(S2)", "FeS2", "FeS₂"]
CANDS = ["Pyrite", "Marcasite", "Foitite", "Ferronordite-(Fe)", "Fenaksite"]
MODELS = [("p23 s2 anneal (demo)", "~/models/rock-olmo/p23c-c7-xml2-s2a/final_fp32"), ("v3l (p22l)", "~/models/rock-olmo/p22l-c6-xml1-s2")]
dev = "cuda:0"
tok = AutoTokenizer.from_pretrained(os.path.expanduser(MODELS[0][1]))
for label, path in MODELS:
    m = AutoModelForCausalLM.from_pretrained(os.path.expanduser(path), dtype=torch.bfloat16).to(dev).eval()
    print(f"\n== {label}")
    for f in NOTATIONS:
        prompt = f'<|fim_prefix|><mineral species="<|fim_suffix|>" formula="{f}">\n</mineral><|fim_middle|>'
        P = tok(prompt, add_special_tokens=False)["input_ids"]
        with torch.no_grad():
            scores = {}
            for c in CANDS:
                full = P + tok(c, add_special_tokens=False)["input_ids"] + [EOS]
                lp = torch.log_softmax(m(torch.tensor([full], device=dev)).logits[0].float(), -1)
                scores[c] = float(sum(lp[k - 1, full[k]] for k in range(len(P), len(full))))
            first = torch.softmax(m(torch.tensor([P], device=dev)).logits[0, -1].float(), -1)
            enc = torch.tensor([P], device=dev)
            greedy = tok.decode(m.generate(enc, max_new_tokens=12, do_sample=False, eos_token_id=EOS, pad_token_id=EOS)[0, len(P):], skip_special_tokens=True)
            beam = m.generate(enc, max_new_tokens=12, do_sample=False, num_beams=8, num_return_sequences=4, eos_token_id=EOS, pad_token_id=EOS,
                              output_scores=True, return_dict_in_generate=True)
            beams = [(tok.decode(s[len(P):], skip_special_tokens=True), round(float(sc), 2)) for s, sc in zip(beam.sequences, beam.sequences_scores)]
        py, f_ = first[tok("Py", add_special_tokens=False)["input_ids"][0]].item(), first[tok("F", add_special_tokens=False)["input_ids"][0]].item()
        print(f"  formula={f!r}: P(first 'Py')={py:.3f} P(first 'F')={f_:.3f} | greedy {greedy!r} | beam-8 top {beams[:3]}")
        print("    whole-name P (to EOS): " + ", ".join(f"{c} {pow(2.718281828, s):.3f}" for c, s in sorted(scores.items(), key=lambda kv: -kv[1])))
    del m; torch.cuda.empty_cache()
