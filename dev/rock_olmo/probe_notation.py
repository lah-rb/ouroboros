#!/usr/bin/env python3
"""formula -> name under every notation family (PROCEDURE §23e; rock venv, one GPU per call).

THE PROBE. The §22 stripped record holding only the formula, PSM order, exactly as the stage-2
formula -> name rows and the demo's canned probe write it:

    <mineral species="▢" formula="Fe³⁺₂O₃">

The formula is the record's own (canonical, §23d's fixed spelling) or one of its
formula_notations.variants. Species in three groups:
  canned    the demo's ten (always in the §23e mix)
  mix       --n species drawn (seeded) from the rest of the mix half: their notation rows were trained
  transfer  --n species drawn from the other half: notation rows never trained for them, so any gain
            there is a convention learned, not a string
Val species are excluded (they are the xml val rows).

PER PROBE: the greedy answer (24 tokens, HF bf16) scored HIT / NEAR (a polymorph: another trained
species with the same record formula) / MISS; the gold name's whole-completion log-probability
(its tokens + <|endoftext|>, teacher-forced); and P(gold's first token). For the canned species
it also scores each polymorph's whole name (pyrite against marcasite).

  ./.venv/bin/python probe_notation.py --model ~/models/rock-olmo/p23e-c7-xml2-s2a/final \\
      --label p23e --device cuda:0 --out bench/notation/p23e.jsonl
  ./.venv/bin/python probe_notation.py --report bench/notation/*.jsonl
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import corpus_xml as cx  # noqa: E402
import formula_notations as fnn  # noqa: E402
import probe_chains as pc  # noqa: E402
from fim_transform import fim_wrap  # noqa: E402

RECORDS = os.path.expanduser("~/corpora/rock-olmo-training/v7/stage2n/docs/xml_records.json")
SEED = 20261020
GROUPS = ("canned", "mix", "transfer")
NOTATIONS = ("canonical",) + fnn.FAMILIES


def build_probes(records_path: str, n: int, seed: int = SEED) -> list[dict]:
    recs = json.load(open(records_path))
    trained = [cx.XmlRecord(**r) for r in recs["trained"]]
    val = {r.species for r in trained if cx.is_val(f"xml:{r.species}")}
    by_formula = collections.defaultdict(list)
    for r in trained:
        by_formula[r.formula].append(r.species)
    pool = sorted((r for r in trained if r.species not in val), key=lambda r: r.species)
    rng = random.Random(seed)
    groups = {
        "canned": [r for r in pool if r.species in fnn.CANNED],
        "mix": rng.sample([r for r in pool if fnn.in_mix(r.species) and r.species not in fnn.CANNED], n),
        "transfer": rng.sample([r for r in pool if not fnn.in_mix(r.species)], n),
    }
    src = fnn.load_sources()
    out = []
    for group, rs in groups.items():
        for rec in rs:
            spellings = {"canonical": rec.formula, **fnn.variants(rec.formula, src.get(rec.species))}
            poly = [s for s in by_formula[rec.formula] if s != rec.species]
            for notation, f in spellings.items():
                text = cx.stripped_record(cx.XmlRecord(**{**rec.__dict__, "formula": f}), {"formula"}, "name")
                pre, suf = text.split(cx.BLANK)
                out.append({"group": group, "species": rec.species, "notation": notation, "formula_shown": f,
                            "record_formula": rec.formula, "polymorphs": poly,
                            "prompt": fim_wrap(pre, "", suf, "psm")})  # fmt: skip
    return out


def whole_name_logprobs(model, tok, prompts: list[str], names: list[str], device: str, batch: int = 32) -> list[tuple[float, float]]:
    """[(log P(name + EOS | prompt), P(name's first token))], right-padded batches."""
    import torch

    out = []
    for b in range(0, len(prompts), batch):
        P = [tok(p)["input_ids"] for p in prompts[b : b + batch]]
        C = [tok(c, add_special_tokens=False)["input_ids"] + [tok.eos_token_id] for c in names[b : b + batch]]
        seqs = [p + c for p, c in zip(P, C)]
        L = max(map(len, seqs))
        ids = torch.full((len(seqs), L), tok.pad_token_id, dtype=torch.long)
        att = torch.zeros((len(seqs), L), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, : len(s)] = torch.tensor(s)
            att[i, : len(s)] = 1
        with torch.no_grad():
            logp = torch.log_softmax(model(input_ids=ids.to(device), attention_mask=att.to(device)).logits.float(), -1)
        for i, (p, c) in enumerate(zip(P, C)):
            pos = torch.arange(len(p) - 1, len(p) + len(c) - 1, device=logp.device)
            tgt = torch.tensor(c, device=logp.device)
            lp = logp[i, pos, tgt]
            out.append((float(lp.sum()), float(lp[0].exp())))
    return out


def run(args) -> int:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    probes = build_probes(args.records, args.n)
    t0 = time.time()
    gens = pc.generate(args.model, [p["prompt"] for p in probes], args.device, 24)
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(args.device).eval()
    gold = whole_name_logprobs(model, tok, [p["prompt"] for p in probes], [p["species"] for p in probes], args.device)
    extra = [(i, n) for i, p in enumerate(probes) if p["group"] == "canned" for n in p["polymorphs"]]
    poly = whole_name_logprobs(model, tok, [probes[i]["prompt"] for i, _ in extra], [n for _, n in extra], args.device)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        for i, (p, gen, (lp, p1)) in enumerate(zip(probes, gens, gold)):
            ans = pc.extract(gen, "xml", "name")
            status = pc.score("name", ans, {"name": p["species"]})
            if status != "HIT" and any(pc.score("name", ans, {"name": s}) == "HIT" for s in p["polymorphs"]):
                status = "NEAR"
            elif status == "NEAR":
                status = "MISS"  # the gold named inside a longer wrong answer is not a polymorph NEAR here
            row = {k: v for k, v in p.items() if k != "prompt"}
            row.update(model=args.label, answer=ans, status=status, gold_logprob=round(lp, 4), gold_first_p=round(p1, 4),
                       polymorph_logprob={n: round(v[0], 4) for (j, n), v in zip(extra, poly) if j == i})  # fmt: skip
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[{time.time() - t0:.0f}s] {len(probes)} probes -> {args.out}")
    return 0


def respell_demo(path_in: str, path_out: str, old_records: str, new_records: str) -> int:
    """The demo's probes.json / validation.json with every record formula in §23d's fixed spelling:
    `formula="..."` in the record and the prompt, the name -> formula gold, the species table; ids
    re-tokenised; the stored references dropped (they were generated on the old spelling)."""
    from transformers import AutoTokenizer

    def table(path):
        d = json.load(open(path))
        return {r["species"]: r["formula"] for g in ("trained", "untouched") for r in d.get(g, [])}

    old, new = table(old_records), table(new_records)
    doc = json.load(open(path_in, encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(os.path.expanduser("~/models/OLMo-2-0425-1B"))
    n = 0
    for p in doc["probes"]:
        o, f = old[p["species"]], new[p["species"]]
        p.pop("reference", None)
        if o == f:
            continue
        for k in ("record", "prompt"):
            p[k] = p[k].replace(f'formula="{cx._esc(o)}"', f'formula="{cx._esc(f)}"')
        if p["target"] == "formula":
            p["gold"] = f
        p["ids"] = tok(p["prompt"])["input_ids"]
        n += 1
    for s in doc.get("species", []):
        s["formula"] = new.get(s["name"], s["formula"])
    json.dump(doc, open(path_out, "w"), ensure_ascii=False, indent=1)
    return n


def respell_val(src_dir: str, name: str, out_dir: str) -> dict:
    """§23d: a borrowed val set (`val-<name>`) with every span passed through the fixed prose pass,
    written beside a link to the original as `val-<name>_respelled`, so --eval-only scores both:
    c7's val-reference still holds the flattened spellings the respelled stage 2 trains away from."""
    import numpy as np
    from formula_norm import normalize_text_formulas
    from packed_dataset import EOS_ID, PAD_ID
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(os.path.expanduser("~/models/OLMo-2-0425-1B"))
    seq = int(json.load(open(os.path.join(src_dir, "manifest.json")))["seq"])
    os.makedirs(out_dir, exist_ok=True)
    json.dump({"seq": seq, "respelled_from": src_dir}, open(os.path.join(out_dir, "manifest.json"), "w"))
    stats = collections.Counter()
    for base in sorted(p[:-4] for p in os.listdir(src_dir) if p.startswith(f"val-{name}-") and p.endswith(".bin") and not p.endswith(".mask.bin")):
        for ext in (".bin", ".mask.bin", ".idx.json"):
            dst = os.path.join(out_dir, base + ext)
            if not os.path.lexists(dst):
                os.symlink(os.path.join(src_dir, base + ext), dst)
        ids = np.fromfile(os.path.join(src_dir, base + ".bin"), dtype="<u4").reshape(-1, seq)
        spans = json.load(open(os.path.join(src_dir, base + ".idx.json")))
        out_ids = np.full_like(ids, PAD_ID)
        out_mask = np.zeros(ids.shape, dtype="u1")
        out_spans = []
        for b, block_spans in enumerate(spans):
            row, new_spans = [], []
            for doc_id, start, end in block_spans:
                piece = ids[b, start:end].tolist()
                eos = bool(piece) and piece[-1] == EOS_ID
                text = tok.decode(piece[:-1] if eos else piece)
                fixed = normalize_text_formulas(text)
                stats["spans"] += 1
                stats["changed"] += fixed != text
                enc = tok(fixed, add_special_tokens=False)["input_ids"] + ([EOS_ID] if eos else [])
                new_spans.append([doc_id, len(row), len(row) + len(enc)])
                row += enc
            row = row[:seq]
            out_ids[b, : len(row)] = row
            out_mask[b, : len(row)] = 1
            out_spans.append(new_spans)
        nb = base.replace(f"val-{name}-", f"val-{name}_respelled-")
        out_ids.astype("<u4").tofile(os.path.join(out_dir, nb + ".bin"))
        out_mask.tofile(os.path.join(out_dir, nb + ".mask.bin"))
        json.dump(out_spans, open(os.path.join(out_dir, nb + ".idx.json"), "w"))
    return dict(stats)


def report(paths: list[str]) -> str:
    rows = [json.loads(line) for p in paths for line in open(p)]
    models = list(dict.fromkeys(r["model"] for r in rows))
    L = ["| group | notation | n | " + " | ".join(f"{m} HIT / +NEAR½ / mean log P" for m in models) + " |",
         "|---|---|---|" + "---|" * len(models)]
    cell = collections.defaultdict(list)
    for r in rows:
        cell[(r["group"], r["notation"], r["model"])].append(r)
    for g in GROUPS:
        for nt in NOTATIONS:
            ns = [len(cell[(g, nt, m)]) for m in models]
            if not any(ns):
                continue
            parts = []
            for m in models:
                rs = cell[(g, nt, m)]
                if not rs:
                    parts.append("–")
                    continue
                hit = sum(r["status"] == "HIT" for r in rs) / len(rs)
                score = sum({"HIT": 1, "NEAR": 0.5}.get(r["status"], 0) for r in rs) / len(rs)
                mlp = sum(r["gold_logprob"] for r in rs) / len(rs)
                parts.append(f"{hit:.2f} / {score:.2f} / {mlp:.2f}")
            L.append(f"| {g} | {nt} | {max(ns)} | " + " | ".join(parts) + " |")
    L.append("")
    for r in rows:
        if r["species"] == "Pyrite" and r["notation"] in ("canonical", "unicode", "unicode_valence", "cif_sum"):
            pl = r.get("polymorph_logprob") or {}
            L.append(f"- {r['model']} pyrite `{r['formula_shown']}` → {r['answer']} ({r['status']}); "
                     f"P(Pyrite) {math.exp(r['gold_logprob']):.3f}, "
                     + ", ".join(f"P({k}) {math.exp(v):.3f}" for k, v in pl.items()))
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--label")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--records", default=RECORDS)
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--out")
    ap.add_argument("--report", nargs="*")
    ap.add_argument("--respell-demo", nargs=2, metavar=("IN", "OUT"), help="§23d: a demo probe file in the fixed spellings")
    ap.add_argument("--respell-val", nargs=3, metavar=("SRC_DIR", "NAME", "OUT_DIR"), help="§23d: a val set through the fixed prose pass")
    args = ap.parse_args()
    if args.respell_val:
        print(respell_val(*args.respell_val))
        return 0
    if args.respell_demo:
        old = os.path.join(os.path.dirname(os.path.dirname(args.records)), "..", "stage2", "docs", "xml_records.json")
        n = respell_demo(*args.respell_demo, os.path.normpath(old), args.records)
        print(f"{n} probes respelled -> {args.respell_demo[1]}")
        return 0
    if args.report:
        print(report(args.report))
        return 0
    if not (args.model and args.label and args.out):
        ap.error("--model, --label and --out (or --report)")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
