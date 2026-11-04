#!/usr/bin/env python3
"""Species geometry along the lineage (the operator, 2026-11-03: "How are the fim embedding vectors looking? Can you compare
the embedding vectors of a few mineral species to make training differences tangible?"; rock venv, one GPU).

Two readings per checkpoint:
  the reserved rows   the input-embedding and lm_head rows of the FIM sentinels and xml7's stop (<|extra_id_0|>): norm,
                      cosine to the lineage root's row, and the head row's cosine to an id no format ever wrote
                      (<|extra_id_5|>: every never-trained id shares one head row) -- has training given it its own?
  the species         a name is several tokens, so its vector is the hidden state at the name's last token under the
                      trained template `<sample>\\n<phase><species>NAME</species>`, at layers 4 / 8 / 12 / 16, centred
                      by the mean over the species set (raw cosines of a model's hidden states all sit near 0.9). Over
                      every pair of a seeded sample of trained species: the Spearman correlation of the centred cosine
                      with the pair's element-set Jaccard, its Raman band overlap (the canonical spectra's strongest
                      eight bands, matched within 8 cm-1) and its name trigram Jaccard (the spelling, the lexical
                      reference); the cosines of chosen pairs (polymorphs, same-anion families, an unrelated pair); the
                      nearest neighbours of a few species.

  ./.venv/bin/python probe_species_geometry.py --device cuda:1 --out bench/xml7/species_geometry.json --report bench/xml7/report_species_geometry.md
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import corpus_xml as cx  # noqa: E402
import corpus_xml_variation as cv  # noqa: E402
import registry  # noqa: E402

MODELS = (("root s2i3-17000", "olmo-s2i3-17000"), ("p27b-s1 (stage 1)", "p27b-c7-xml4-r44-s1"), ("p27b-s2a (xml4)", "p27b-c7-xml4-r44-s2a"),
          ("p28-s2a (xml5)", "p28-c7-xml5-r45-s2a"), ("p28b-s2a (xml5)", "p28b-c7-xml5-r46-s2a"), ("p28c-s2a (xml6)", "p28c-c7-xml6-r47-s2a"),
          ("p28d-s2a (xml7)", "p28d-c7-xml7-r48-s2a"))  # fmt: skip
RESERVED = {"<|fim_prefix|>": 100258, "<|fim_middle|>": 100259, "<|fim_suffix|>": 100260, "<|extra_id_0|> (stop)": 100256}
UNTRAINED = 100270  # <|extra_id_5|>: never written by any corpus
LAYERS = (4, 8, 12, 16)
PAIRS = (("Calcite", "Aragonite", "CaCO3 polymorphs"), ("Pyrite", "Marcasite", "FeS2 polymorphs"), ("Quartz", "Cristobalite", "SiO2 polymorphs"),
         ("Rutile", "Anatase", "TiO2 polymorphs"), ("Calcite", "Dolomite", "carbonates"), ("Calcite", "Magnesite", "carbonates"),
         ("Gypsum", "Anhydrite", "Ca sulfates"), ("Anhydrite", "Celestine", "sulfates"), ("Hematite", "Goethite", "Fe oxides"),
         ("Albite", "Orthoclase", "feldspars"), ("Kleinite", "Mackinawite", "unrelated (the Kleinite case)"), ("Calcite", "Quartz", "unrelated"),
         ("Pyrite", "Gypsum", "unrelated"))  # fmt: skip
NEIGHBOURS = ("Calcite", "Pyrite", "Quartz", "Kleinite")
TEMPLATE = "<sample>\n<phase><species>{}</species>"


def band_overlap(a: list[float], b: list[float], tol: float = 8.0) -> float:
    """The share of the two band lists that has a partner in the other within `tol` cm-1."""
    if not a or not b:
        return 0.0
    hit = sum(any(abs(x - y) <= tol for y in b) for x in a) + sum(any(abs(y - x) <= tol for x in a) for y in b)
    return hit / (len(a) + len(b))


def trigrams(name: str) -> set[str]:
    s = f"  {name.lower()} "
    return {s[i : i + 3] for i in range(len(s) - 2)}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    from scipy.stats import spearmanr

    return float(spearmanr(x, y).correlation)


def name_vectors(model, tok, names: list[str], device: str, batch: int = 64) -> dict[int, np.ndarray]:
    """{layer: [n, d]} hidden states at each name's last token (the token covering its last character)."""
    import torch

    out = {L: [] for L in LAYERS}
    for i in range(0, len(names), batch):
        chunk = names[i : i + batch]
        texts = [TEMPLATE.format(cx._esc(n)) for n in chunk]
        enc = tok(texts, return_offsets_mapping=True, add_special_tokens=False, padding=True, return_tensors="pt")
        idx = []
        for j, n in enumerate(chunk):
            end = len("<sample>\n<phase><species>") + len(cx._esc(n))
            offs = enc["offset_mapping"][j].tolist()
            idx.append(max(k for k, (s, e) in enumerate(offs) if e > s and s < end))
        with torch.no_grad():
            hs = model(input_ids=enc["input_ids"].to(device), attention_mask=enc["attention_mask"].to(device), output_hidden_states=True).hidden_states
        for L in LAYERS:
            out[L].append(torch.stack([hs[L][j, k] for j, k in enumerate(idx)]).float().cpu().numpy())
    return {L: np.concatenate(v) for L, v in out.items()}


def centred_cos(v: np.ndarray) -> np.ndarray:
    c = v - v.mean(0, keepdims=True)
    c /= np.linalg.norm(c, axis=1, keepdims=True)
    return c @ c.T


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--n", type=int, default=400, help="the seeded sample of trained species (the chosen ones added)")
    ap.add_argument("--seed", type=int, default=20261103)
    ap.add_argument("--out", default="bench/xml7/species_geometry.json")
    ap.add_argument("--report", default="bench/xml7/report_species_geometry.md")
    a = ap.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    recs = json.load(open(os.path.expanduser("~/corpora/rock-olmo-training/v7/stage2fb/docs/xml_records.json")))
    canon, _, _ = cv.load_spectra()
    trained = [cx.XmlRecord(**r) for r in recs["trained"] if r["species"] in canon and not cx.is_val(f"xml:{r['species']}")]
    by = {r.species: r for r in trained}
    chosen = sorted({n for p in PAIRS for n in p[:2]} | set(NEIGHBOURS))
    pool = sorted(set(by) - set(chosen))
    names = chosen + random.Random(a.seed).sample(pool, a.n)
    els = [set(cx.record_elements(by[n]).split()) for n in names]
    bands = [[p for p, _ in sorted(canon[n], key=lambda x: -x[1])[:8]] for n in names]
    tri = [trigrams(n) for n in names]
    iu = np.triu_indices(len(names), 1)
    E = np.array([jaccard(els[i], els[j]) for i, j in zip(*iu)])
    B = np.array([band_overlap(bands[i], bands[j]) for i, j in zip(*iu)])
    T = np.array([jaccard(tri[i], tri[j]) for i, j in zip(*iu)])
    reg = registry.load()
    tok = AutoTokenizer.from_pretrained(os.path.expanduser("~/models/OLMo-2-0425-1B"))
    tok.pad_token = "<|pad|>"
    res, root = [], {}
    for label, name in MODELS:
        path = registry.resolve(reg, name)
        model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16).to(a.device).eval()
        emb = model.get_input_embeddings().weight.detach().float().cpu()
        head = model.get_output_embeddings().weight.detach().float().cpu()
        rows = {}
        for k, i in RESERVED.items():
            r = {"emb_norm": float(emb[i].norm()), "head_norm": float(head[i].norm()),
                 "head_cos_untrained": float(torch.nn.functional.cosine_similarity(head[i], head[UNTRAINED], dim=0))}
            if root:
                r["emb_cos_root"] = float(torch.nn.functional.cosine_similarity(emb[i], root["emb"][i], dim=0))
                r["head_cos_root"] = float(torch.nn.functional.cosine_similarity(head[i], root["head"][i], dim=0))
            rows[k] = r
        ordinary = {"emb_norm_median": float(emb[:100000].norm(dim=1).median()), "head_norm_median": float(head[:100000].norm(dim=1).median())}
        if not root:
            root = {"emb": emb, "head": head}
        V = name_vectors(model, tok, names, a.device)
        layers = {}
        for L in LAYERS:
            C = centred_cos(V[L])
            c = C[iu]
            layers[L] = {"spearman_elements": spearman(c, E), "spearman_bands": spearman(c, B), "spearman_spelling": spearman(c, T),
                         "pairs": {f"{x} / {y}": float(C[names.index(x), names.index(y)]) for x, y, _ in PAIRS},
                         "neighbours": {n: [names[j] for j in np.argsort(-C[names.index(n)]) if j != names.index(n)][:5] for n in NEIGHBOURS}}
        res.append({"label": label, "name": name, "reserved": rows, "ordinary": ordinary, "layers": layers})
        print(label, {L: round(layers[L]["spearman_elements"], 3) for L in LAYERS}, flush=True)
        del model
        torch.cuda.empty_cache()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump({"names": names, "n_pairs": int(len(E)), "models": res}, open(a.out, "w"), indent=1)
    open(a.report, "w").write(report(res, names, len(E)))
    print("wrote", a.out, a.report)
    return 0


def report(res: list[dict], names: list[str], n_pairs: int) -> str:
    L = [f"### Species geometry along the lineage ({len(names)} trained species, {n_pairs:,} pairs; `probe_species_geometry.py`)", "",
         "**The reserved rows** (input-embedding norm; lm_head row's cosine to the shared never-trained head row, <|extra_id_5|>):", "",
         "| model | ordinary emb / head norm | " + " | ".join(RESERVED) + " |", "|---|---|" + "---|" * len(RESERVED)]
    for m in res:
        cells = [f"{r['emb_norm']:.2f} / head·untrained {r['head_cos_untrained']:.3f}" for r in m["reserved"].values()]
        L.append(f"| {m['label']} | {m['ordinary']['emb_norm_median']:.2f} / {m['ordinary']['head_norm_median']:.2f} | " + " | ".join(cells) + " |")
    for Lyr in (8, 16):
        L += ["", f"**Layer {Lyr}: what the species geometry tracks** (Spearman over every pair, centred cosines):", "",
              "| model | element sets | Raman bands | spelling |", "|---|---|---|---|"]
        for m in res:
            d = m["layers"][str(Lyr)] if str(Lyr) in m["layers"] else m["layers"][Lyr]
            L.append(f"| {m['label']} | {d['spearman_elements']:+.3f} | {d['spearman_bands']:+.3f} | {d['spearman_spelling']:+.3f} |")
    lyr = 16
    L += ["", f"**Chosen pairs, layer {lyr}** (centred cosine; 0 = the average pair):", "", "| pair | kind | " + " | ".join(m["label"] for m in res) + " |",
          "|---|---|" + "---|" * len(res)]
    for x, y, kind in PAIRS:
        L.append(f"| {x} / {y} | {kind} | " + " | ".join(f"{(m['layers'].get(lyr) or m['layers'][str(lyr)])['pairs'][f'{x} / {y}']:+.2f}" for m in res) + " |")
    L += ["", f"**Nearest neighbours, layer {lyr}** (of the {len(names)}):", ""]
    for n in NEIGHBOURS:
        L.append(f"- {n}: " + "; ".join(f"{m['label']}: {', '.join((m['layers'].get(lyr) or m['layers'][str(lyr)])['neighbours'][n])}" for m in (res[0], res[-1])))
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
