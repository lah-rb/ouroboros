#!/usr/bin/env python3
"""Operator, 2026-10-31: "token sets are seeing split attention now where before they could be a simple lookup" --
look under the hood of the clean-key lookup. For the T-60 species, the lookup prompt with the 6 strongest bands (the
probe's clean key) and with the 12 strongest (the instrument-list length xml5 trained on), for p27b and p28-s2a:

  * attention from the answering position (the <|fim_middle|> token, whose next token is the first of the name)
    onto the band elements, eager attention, every layer, mean over heads: the mass on bands, and how it is spread
    over the bands (normalised max share, Herfindahl, entropy) -- a lookup that "splits" would concentrate on a subset;
  * the next-token distribution: P(gold's first token), top-1 probability, entropy, top-1 right.

Writes one JSON line per (model, key, species) and prints the means.
"""
import json
import math
import os
import re
import sys

sys.path.insert(0, "/home/lah-rb/Repos/ouroboros/dev/rock_olmo")
import torch  # noqa: E402

import corpus_xml as cx  # noqa: E402
import corpus_xml2 as x2  # noqa: E402
import corpus_xml4 as x4  # noqa: E402
import corpus_xml_variation as cv  # noqa: E402
import probe_libs as pl  # noqa: E402
import probe_xml2 as px  # noqa: E402

MODELS = {"p27b": "/home/lah-rb/models/rock-olmo/p27b-c7-xml4-r44-s2a/final",
          "p28-s2a": "/home/lah-rb/models/rock-olmo/p28-c7-xml5-r45-s2a/final"}
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "split_attention.jsonl")
DEV = sys.argv[1] if len(sys.argv) > 1 else "cuda:1"
BAND = re.compile(r"<band[^>]*>[\d ]+</band>")


def prompts():
    trained, _, _ = pl.load(pl.RECORDS)
    by = {r.species: r for r in trained}
    canon, _, _ = cv.load_spectra()
    T, _ = px.groups(pl.RECORDS)
    out = []
    for sp in T:
        for k in (6, 12):
            top = x2.sv.strongest(canon[sp], k)
            s = px._sample(top, [frozenset({0})] * len(top), [(sp, cx.record_elements(by[sp]))], rel=True, kind="single")
            p = x4.prompt(x4.lookup_parts(x4.group_text([(b, r) for b, r, _ in s.bands], s.show_rel)))
            out.append((sp, k, len(s.bands), p))
    return out


def band_token_sets(tok, prompt):
    enc = tok(prompt, return_offsets_mapping=True, add_special_tokens=False)
    spans = [m.span() for m in BAND.finditer(prompt)]
    sets = []
    for a, b in spans:
        sets.append([i for i, (x, y) in enumerate(enc["offset_mapping"]) if y > a and x < b and y > x])
    return enc["input_ids"], sets


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    items = prompts()
    rows = []
    for label, path in MODELS.items():
        tok = AutoTokenizer.from_pretrained(path)
        model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, attn_implementation="eager").to(DEV).eval()
        for sp, k, nb, p in items:
            ids, sets = band_token_sets(tok, p)
            assert len(sets) == nb and all(sets), (sp, k, nb, len(sets))
            x = torch.tensor([ids], device=DEV)
            with torch.no_grad():
                o = model(x, output_attentions=True)
            logits = o.logits[0, -1].float()
            probs = torch.softmax(logits, -1)
            gold_first = tok(sp, add_special_tokens=False)["input_ids"][0]
            top1 = int(probs.argmax())
            ent = float(-(probs * torch.log(probs.clamp_min(1e-12))).sum())
            layers = []
            for att in o.attentions:  # [1, heads, q, k]
                row = att[0, :, -1, :].float()  # heads x k
                mean_row = row.mean(0)
                shares = torch.tensor([float(mean_row[s].sum()) for s in sets])
                mass = float(shares.sum())
                pn = shares / max(mass, 1e-12)
                hhi = float((pn**2).sum())
                h = float(-(pn * torch.log(pn.clamp_min(1e-12))).sum()) / math.log(len(sets))
                # per head: how concentrated each head's band attention is, averaged over heads
                per_head = []
                for hd in range(row.shape[0]):
                    sh = torch.tensor([float(row[hd][s].sum()) for s in sets])
                    m = float(sh.sum())
                    if m > 1e-6:
                        q = sh / m
                        per_head.append(float((q**2).sum()))
                layers.append({"mass": mass, "max_share": float(pn.max()), "hhi": hhi, "entropy_norm": h,
                               "hhi_per_head": sum(per_head) / max(1, len(per_head)), "top_band": int(pn.argmax())})
            rows.append({"model": label, "k": k, "species": sp, "n_bands": nb, "p_gold_first": float(probs[gold_first]),
                         "top1_prob": float(probs[top1]), "top1_right": top1 == gold_first, "entropy": ent,
                         "top1_text": tok.decode([top1]), "layers": layers})
        del model
        torch.cuda.empty_cache()
    with open(OUT, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    # summary
    L = len(rows[0]["layers"])
    print(f"{'model':8s} {'k':>2s} | p_gold  top1p  H(out) top1ok | band mass  max share  HHI   HHI/head  (mean over layers; then layers 0-3 / 4-11 / 12+)")
    for label in MODELS:
        for k in (6, 12):
            rs = [r for r in rows if r["model"] == label and r["k"] == k]
            m = lambda key: sum(r[key] for r in rs) / len(rs)  # noqa: E731
            def lm(key, lo=0, hi=L):
                return sum(l[key] for r in rs for l in r["layers"][lo:hi]) / (len(rs) * (hi - lo))
            print(f"{label:8s} {k:>2d} | {m('p_gold_first'):.3f}  {m('top1_prob'):.3f}  {m('entropy'):.2f}  {sum(r['top1_right'] for r in rs)/len(rs):.2f}  | "
                  f"{lm('mass'):.3f}     {lm('max_share'):.3f}     {lm('hhi'):.3f}  {lm('hhi_per_head'):.3f} | "
                  f"early {lm('mass',0,4):.3f}/{lm('hhi',0,4):.3f}  mid {lm('mass',4,12):.3f}/{lm('hhi',4,12):.3f}  late {lm('mass',12,L):.3f}/{lm('hhi',12,L):.3f}")
    # uniform HHI reference
    print(f"uniform HHI: k6 {1/6:.3f}, k12 {1/12:.3f}; layers {L}")


if __name__ == "__main__":
    main()
