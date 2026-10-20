#!/usr/bin/env python3
"""Whole-name decoding for the name-target probes (operator, 2026-10-20; rock venv, GPU).

Greedy decoding commits to the first token, so a name whose first token is shared by several rivals loses to the
pooled rivals even when it is the most probable complete name (bench/diag/pyrite_formula). Here every species name in
the XML records (1,785) is scored as the blank's completion -- its tokens plus <|endoftext|>, which ends every stage-2
completion -- and the answer is the most probable whole name. Invented names cannot come out.

For each name-target probe of the demo (canned bands>name / bands+lines>name / formula>name, the T-60 bands>name
validation set, and the 1,666-species cue set) and each --model, it writes one row: the top name, its verdict under
demo_scoring, the top 5 with log-probabilities, and the gold name's rank. The prompt runs once; its KV cache is
repeated for every chunk of candidate names.

  cd dev/rock_olmo && ./.venv/bin/python candle_demo/whole_name.py --model p23s2=~/models/rock-olmo/p23c-c7-xml2-s2a/final_fp32
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

import probe_chains as pc  # noqa: E402
from demo_scoring import judge  # noqa: E402

EOS = 100257
NAME_PAIRS = ("bands>name", "bands+lines>name", "formula>name")


def species_names() -> list[str]:
    d = json.load(open(pc.RECORDS))
    return sorted({r["species"] for g in ("trained", "untouched") for r in d[g]})


def probes() -> list[dict]:
    """[{id, set, pair, prompt, species, gold}] for every name-target probe the demo shows or rates."""
    out = []
    for p in json.load(open(os.path.join(HERE, "probes.json")))["probes"]:
        if p["pair"] in NAME_PAIRS:
            out.append({"id": p["id"], "set": "canned", "pair": p["pair"], "prompt": p["prompt"], "species": p["species"]})
    for p in json.load(open(os.path.join(HERE, "validation.json")))["probes"]:
        if p["pair"] in NAME_PAIRS:
            out.append({"id": p["id"], "set": "validation", "pair": p["pair"], "prompt": p["prompt"], "species": p["species"]})
    cue = json.load(open(os.path.join(HERE, "cue_probes.json")))
    gold = {s["name"]: s for s in cue["species"]}
    for p in cue["probes"]:
        out.append({"id": p["id"], "set": "cues", "pair": p["pair"], "prompt": p["prompt"], "species": p["species"], "gold": gold[p["species"]]})
    return out


@torch.no_grad()
def score_all(model, prompt_ids: list[int], cands: list[list[int]], lengths: torch.Tensor, chunk: int, dev: str) -> torch.Tensor:
    """log P(name + EOS | prompt) for every candidate (token lists ending in EOS, sorted by length)."""
    out = model(torch.tensor([prompt_ids], device=dev), use_cache=True)
    first = torch.log_softmax(out.logits[0, -1].float(), -1)
    base = out.past_key_values
    T = len(prompt_ids)
    scores = torch.empty(len(cands))
    for s in range(0, len(cands), chunk):
        batch = cands[s : s + chunk]
        B, L = len(batch), max(len(c) for c in batch)
        ids = torch.full((B, L), EOS, dtype=torch.long)
        for i, c in enumerate(batch):
            ids[i, : len(c)] = torch.tensor(c)
        ln = lengths[s : s + B]
        mask = torch.ones(B, T + L, dtype=torch.long)
        mask[:, T:] = (torch.arange(L)[None, :] < ln[:, None]).long()
        cache = copy.deepcopy(base)
        cache.batch_repeat_interleave(B)
        ids_d = ids.to(dev)
        logits = model(ids_d, past_key_values=cache, attention_mask=mask.to(dev)).logits.float()  # [B, L, V]
        tok = torch.empty(B, L, device=dev)
        tok[:, 0] = first[ids_d[:, 0]]
        if L > 1:
            prev = logits[:, :-1]
            tok[:, 1:] = prev.gather(-1, ids_d[:, 1:, None])[..., 0] - torch.logsumexp(prev, -1)
        valid = (torch.arange(L, device=dev)[None, :] < ln.to(dev)[:, None]).float()
        scores[s : s + B] = (tok * valid).sum(1).cpu()
        del logits, cache
    return scores


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True, metavar="KEY=PATH")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--limit", type=int, default=0, help="debug: the first N probes")
    ap.add_argument("--only", default="", help="debug: probe ids, comma-separated")
    ap.add_argument("--out", default=os.path.join(HERE, "wholename.jsonl"))
    a = ap.parse_args()

    names = species_names()
    jobs = probes()
    if a.only:
        jobs = [j for j in jobs if j["id"] in set(a.only.split(","))]
    if a.limit:
        jobs = jobs[: a.limit]
    golds = {}
    rows = [json.loads(line) for line in open(a.out)] if os.path.exists(a.out) else []
    for spec in a.model:
        key, path = spec.split("=", 1)
        path = os.path.expanduser(path)
        t0 = time.time()
        tok = AutoTokenizer.from_pretrained(path)
        enc = [tok(n, add_special_tokens=False)["input_ids"] + [EOS] for n in names]
        order = sorted(range(len(names)), key=lambda i: len(enc[i]))
        cands = [enc[i] for i in order]
        cand_names = [names[i] for i in order]
        lengths = torch.tensor([len(c) for c in cands])
        model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).to(a.device).eval()
        rows = [r for r in rows if r.get("model") != key]
        for k, j in enumerate(jobs):
            P = tok(j["prompt"], add_special_tokens=False)["input_ids"]
            sc = score_all(model, P, cands, lengths, a.chunk, a.device)
            top = torch.topk(sc, 5)
            best = cand_names[int(top.indices[0])]
            g = j.get("gold") or golds.setdefault(j["species"], pc.load_gold(j["species"]))
            _, status = judge(j["pair"], best, g)
            gi = cand_names.index(j["species"]) if j["species"] in cand_names else None
            rank = int((sc > sc[gi]).sum()) + 1 if gi is not None else None
            rows.append({"type": "wholename", "model": key, "set": j["set"], "probe": j["id"], "answer": best, "status": status,
                         "gold_rank": rank, "gold_logp": round(float(sc[gi]), 3) if gi is not None else None,
                         "top5": [[cand_names[int(i)], round(float(v), 3)] for v, i in zip(top.values, top.indices)]})
            if (k + 1) % 250 == 0:
                print(f"  {key}: {k + 1}/{len(jobs)} ({time.time() - t0:.0f}s)", flush=True)
        del model
        torch.cuda.empty_cache()
        mine = [r for r in rows if r["model"] == key]
        for st in ("canned", "validation", "cues"):
            sub = [r for r in mine if r["set"] == st]
            if sub:
                print(f"[{time.time() - t0:.0f}s] {key} {st}: HIT {sum(r['status'] == 'HIT' for r in sub)}/{len(sub)}, "
                      f"NEAR {sum(r['status'] == 'NEAR' for r in sub)}", flush=True)
    tmp = a.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, a.out)
    print(f"wrote {a.out} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
