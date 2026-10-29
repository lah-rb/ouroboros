#!/usr/bin/env python3
"""copy_suffix read two ways on items no gauge was tuned on (PROCEDURE §27 "Paused at stage-1 step 1,600").

Exact match is probe_fim_recovery's judge (PSM prompt up to <|fim_middle|>, greedy, <= 8 new tokens, fp32). The
ANSWER NLL is the gold answer's loss under the same prompt, written with or without its leading space (the model
writes " 10", not "10"; the two are combined as log(p(a) + p(" " + a))): a continuous reading with far less noise
than a 0/1 judgement (s.e. about 0.05 a reading and 0.02 for a paired step on the 2,171 items, where exact match
moves by 0.01 per reading). The default items are the two fresh §27 sets:
  val_fresh  571 items from the held-out val docs, seed 20261030
  unseen    1,600 items from stage-0 training docs no checkpoint up to step 3,000 had seen, seed 20261031
One JSON per model in --out-dir (exact_by_item, nll_by_item, the per-form NLLs, the generations), and
items_meta.json (set, subset, numeric, doc_id, answer) for paired comparisons.

  ./.venv/bin/python probe_copy_nll.py --device cuda:0 --out-dir bench/p27_s0_dense/fresh \\
      --models s1b-1600=~/models/rock-olmo/p27b-c7-xml4-r44-s1/checkpoint-1600
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from fim_transform import SENTINEL_SETS, SPM_STYLES, fim_wrap  # noqa: E402
from probe_fim_recovery import _judge  # noqa: E402

DOCS = os.path.expanduser("~/corpora/rock-olmo-training/v6/stage0/docs")
ITEM_SETS = (f"val_fresh={DOCS}/fim_recovery_items_fresh_s20261030.json", f"unseen={DOCS}/fim_recovery_items_unseen_s20261031.json")
TOKENIZER = os.path.expanduser("~/models/OLMo-2-0425-1B")


def load_items(specs: list[str]) -> list[dict]:
    items = []
    for spec in specs:
        name, path = spec.split("=", 1)
        items += [dict(it, set=name) for it in json.load(open(os.path.expanduser(path)))]
    return items


def answer_nll(model, prompts: list[list[int]], answers: list[list[int]], pad: int, device: str, batch: int) -> list[float]:
    """Sum of -log p over each answer's tokens after its prompt. Only the answer rows go through the log-softmax:
    fp32 logits over a 100k vocabulary for whole ~800-token rows run a 3090 out of memory at batch 16."""
    out = []
    for b in range(0, len(prompts), batch):
        rows = range(b, min(b + batch, len(prompts)))
        seqs = [prompts[i] + answers[i] for i in rows]
        width = max(map(len, seqs))
        ids = torch.full((len(seqs), width), pad)
        att = torch.zeros((len(seqs), width), dtype=torch.long)
        for j, s in enumerate(seqs):
            ids[j, : len(s)] = torch.tensor(s)
            att[j, : len(s)] = 1
        logits = model(input_ids=ids.to(device), attention_mask=att.to(device)).logits
        for j, i in enumerate(rows):
            st, tgt = len(prompts[i]), torch.tensor(answers[i], device=device)
            lp = torch.log_softmax(logits[j, st - 1 : st - 1 + len(answers[i])].float(), -1)
            out.append(float(-lp.gather(1, tgt[:, None]).sum()))
        del logits
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", required=True, help="name=DIR[,name=DIR...]")
    ap.add_argument("--items", nargs="*", default=list(ITEM_SETS), help="set=PATH ... (default: the two fresh §27 sets)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--gen-batch", type=int, default=16)
    ap.add_argument("--nll-batch", type=int, default=4)
    a = ap.parse_args()
    items = load_items(a.items)
    os.makedirs(a.out_dir, exist_ok=True)
    meta = [{k: it.get(k) for k in ("set", "subset", "numeric", "doc_id", "answer")} for it in items]
    json.dump(meta, open(os.path.join(a.out_dir, "items_meta.json"), "w"))
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    sentinels = SENTINEL_SETS["olmo"]
    style = SPM_STYLES.get("olmo", "suffix_first")
    prompts = [fim_wrap(it["prefix"], "", it["suffix"], "psm", tokens=sentinels, spm_style=style) for it in items]
    P = [tok(p, add_special_tokens=False)["input_ids"] for p in prompts]
    bare = [tok(it["answer"], add_special_tokens=False)["input_ids"] for it in items]
    spaced = [tok(" " + it["answer"], add_special_tokens=False)["input_ids"] for it in items]
    for spec in a.models.split(","):
        name, path = spec.split("=", 1)
        out = os.path.join(a.out_dir, f"{name}.json")
        if os.path.exists(out):
            print(f"{name}: done, skipped", flush=True)
            continue
        t0 = time.time()
        model = AutoModelForCausalLM.from_pretrained(os.path.expanduser(path), dtype=torch.float32).to(a.device).eval()
        gens: list[str] = []
        with torch.no_grad():
            tok.padding_side = "left"
            for b in range(0, len(prompts), a.gen_batch):
                enc = tok(prompts[b : b + a.gen_batch], return_tensors="pt", padding=True, add_special_tokens=False).to(a.device)
                o = model.generate(**enc, max_new_tokens=8, do_sample=False, pad_token_id=tok.pad_token_id)
                gens += [tok.decode(r[enc["input_ids"].shape[1] :], skip_special_tokens=True) for r in o]
            n1 = answer_nll(model, P, bare, tok.pad_token_id, a.device, a.nll_batch)
            n2 = answer_nll(model, P, spaced, tok.pad_token_id, a.device, a.nll_batch)
        nll = [float(-torch.logaddexp(torch.tensor(-x), torch.tensor(-y))) for x, y in zip(n1, n2)]  # either form
        exact = [int(_judge(it["answer"], g)[0]) for it, g in zip(items, gens)]
        json.dump({"model": name, "path": path, "exact_by_item": exact, "nll_by_item": nll, "nll_bare": n1, "nll_space": n2,
                   "n_answer_tokens": [len(x) for x in bare], "gens": [g[:40] for g in gens], "seconds": round(time.time() - t0)},
                  open(out, "w"))  # fmt: skip
        print(f"{name}: exact {sum(exact) / len(exact):.3f} mean answer NLL {sum(nll) / len(nll):.3f} ({round(time.time() - t0)} s)", flush=True)
        del model
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
