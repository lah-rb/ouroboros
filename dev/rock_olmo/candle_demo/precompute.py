#!/usr/bin/env python3
"""Precompute the demo page's model responses as JSONL (rock venv; GPU by default).

For each --model, in order: every canned probe (probes.json) and every validation probe
(validation.json, the §22l T group: 60 trained species × bands>name, name>formula, name>bands),
greedy, at the probe's own max_new, without stop strings -- exactly as build_probes.py made its
bf16 references (probe_chains.generate: left-padded batches of 16, grouped by max_new) -- and
scored with build_probes.judge. The per-pair HIT rates over the validation set go in the meta line.

Writes
  responses.jsonl             a meta line, then one response per canned probe × model
                              (build_page.py inlines it; the page can also load it directly)
  responses.validation.jsonl  the same for the validation probes: the generations behind the rates

  cd dev/rock_olmo
  ./.venv/bin/python candle_demo/precompute.py \\
      --model "base=OLMo 2 1B base=base" \\
      --model "p23s1=p23 stage 1=p23-c7-xml2-s1-e164" \\
      --model "p23s2=p23 stage 2=<checkpoint dir or registry name>" \\
      --featured p23s2
  python3 candle_demo/build_page.py

--model is KEY=LABEL=PATH; PATH is a checkpoint directory or a registry name (models.json, as
`registry.py resolve` reads it). The order of --model is the page's display order. --featured
defaults to the last model. On --device cpu the models run in float32 (slow; for checks):
  ./.venv/bin/python candle_demo/precompute.py --limit 2 --device cpu --model "base=OLMo 2 1B base=base"
"""

from __future__ import annotations

import argparse
import collections
import gc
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
import registry  # noqa: E402
from build_probes import judge  # noqa: E402

BATCH = 16  # probe_chains.generate's batch size: the same left padding as the references
DTYPES = {"bf16": torch.bfloat16, "fp32": torch.float32}


def model_spec(spec: str) -> dict:
    parts = [s.strip() for s in spec.split("=", 2)]
    if len(parts) != 3 or not all(parts):
        raise argparse.ArgumentTypeError(f"--model wants KEY=LABEL=PATH, got {spec!r}")
    return {"key": parts[0], "label": parts[1], "source": parts[2]}


def resolve(source: str) -> str:
    """A checkpoint directory, or a registry name resolved through models.json."""
    path = os.path.expanduser(source)
    if os.path.isdir(path):
        return path
    try:
        path = registry.resolve(registry.load(), source)
    except KeyError as e:
        raise SystemExit(f"{source}: neither a directory nor a registry name ({e})") from None
    if not os.path.isdir(path):
        raise SystemExit(f"{source} -> {path}: no such directory")
    return path


_GOLD: dict[str, dict] = {}


def gold(species: str) -> dict:
    if species not in _GOLD:
        _GOLD[species] = pc.load_gold(species)
    return _GOLD[species]


@torch.no_grad()
def generate(model, tok, prompts: list[str], device: str, max_new: int) -> list[str]:
    """probe_chains.generate without the per-call model load (it is loaded once per model here)."""
    out = []
    for b in range(0, len(prompts), BATCH):
        enc = tok(prompts[b : b + BATCH], return_tensors="pt", padding=True).to(device)
        gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
        out += [tok.decode(r[enc["input_ids"].shape[1] :], skip_special_tokens=True) for r in gen]
    return out


def run_set(model, tok, probes: list[dict], device: str) -> dict[str, str]:
    """{probe id: generation}, grouped by max_new as build_probes.reference() grouped them."""
    texts = {}
    for max_new in sorted({p["max_new"] for p in probes}):
        sub = [p for p in probes if p["max_new"] == max_new]
        for p, text in zip(sub, generate(model, tok, [p["prompt"] for p in sub], device, max_new)):
            texts[p["id"]] = text
    return texts


def write_jsonl(path: str, rows: list[dict]) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        for o in rows:
            fh.write(json.dumps(o, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def by_pair(rows: list[dict], probes: dict[str, dict]) -> dict[str, list[bool]]:
    out = collections.defaultdict(list)
    for r in rows:
        out[probes[r["probe"]]["pair"]].append(r["status"] == "HIT")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", action="append", type=model_spec, required=True, metavar="KEY=LABEL=PATH",
                    help="repeatable; the order is the page's display order")
    ap.add_argument("--featured", help="the model the page highlights (default: the last --model)")
    ap.add_argument("--device", default="cuda:0", help="cuda:0 (default) or cpu")
    ap.add_argument("--dtype", choices=("auto", "bf16", "fp32"), default="auto", help="auto: bf16 on CUDA, fp32 on CPU")
    ap.add_argument("--probes", default=os.path.join(HERE, "probes.json"), help="canned probes")
    ap.add_argument("--validation", default=os.path.join(HERE, "validation.json"), help="the rate set")
    ap.add_argument("--out", help="default responses.jsonl here (responses.debug.jsonl with --limit)")
    ap.add_argument("--limit", type=int, default=0, help="debug: only the first N probes of each set")
    args = ap.parse_args()

    keys = [m["key"] for m in args.model]
    if len(set(keys)) != len(keys):
        raise SystemExit(f"duplicate model keys: {keys}")
    featured = args.featured or keys[-1]
    if featured not in keys:
        raise SystemExit(f"--featured {featured!r} is not one of {keys}")
    dtype_name = args.dtype if args.dtype != "auto" else ("bf16" if args.device.startswith("cuda") else "fp32")
    out = args.out or os.path.join(HERE, "responses.debug.jsonl" if args.limit else "responses.jsonl")
    val_out = (out[: -len(".jsonl")] if out.endswith(".jsonl") else out) + ".validation.jsonl"
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    paths = {m["key"]: resolve(m["source"]) for m in args.model}  # fail before any model loads

    canned = json.load(open(args.probes, encoding="utf-8"))["probes"]
    val = json.load(open(args.validation, encoding="utf-8"))["probes"]
    if args.limit:
        canned, val = canned[: args.limit], val[: args.limit]
    canned_by_id = {p["id"]: p for p in canned}
    val_by_id = {p["id"]: p for p in val}
    n_species = len({p["species"] for p in val})

    t_all = time.time()
    canned_rows, val_rows, metas = [], [], []
    for m in args.model:
        key, path = m["key"], paths[m["key"]]
        t0 = time.time()
        tok = AutoTokenizer.from_pretrained(path)
        tok.padding_side = "left"
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(path, dtype=DTYPES[dtype_name]).to(args.device).eval()
        drift = [p["id"] for p in canned + val if p.get("ids") and tok(p["prompt"])["input_ids"] != p["ids"]]
        if drift:
            print(f"WARNING {key}: {len(drift)} prompts tokenize differently from the stored ids, e.g. {drift[:3]}")
        mine = {}
        for name, probes, sink in (("canned", canned, canned_rows), ("validation", val, val_rows)):
            texts = run_set(model, tok, probes, args.device)
            mine[name] = []
            for p in probes:
                ans, status = judge(p["pair"], texts[p["id"]], gold(p["species"]))
                row = {"type": "response", "model": key, "probe": p["id"], "text": texts[p["id"]],
                       "answer": ans, "status": status}
                sink.append(row)
                mine[name].append(row)
        del model
        gc.collect()
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()

        hits = by_pair(mine["validation"], val_by_id)
        rates = {pair: round(sum(v) / len(v), 4) for pair, v in hits.items()}
        metas.append({"key": key, "label": m["label"], "source": m["source"], "path": path, "rates": rates,
                      "counts": {pair: [sum(v), len(v)] for pair, v in hits.items()}, "n_species": n_species})
        canned_hits = by_pair(mine["canned"], canned_by_id)
        print(f"[{time.time() - t0:.0f}s] {key} ({m['label']}) <- {path}")
        print("  validation: " + ", ".join(f"{pair} {sum(v)}/{len(v)}" for pair, v in hits.items()))
        print("  canned:     " + ", ".join(f"{pair} {sum(v)}/{len(v)}" for pair, v in canned_hits.items()))
        stored = [(r, canned_by_id[r["probe"]]["reference"][key]) for r in mine["canned"]
                  if key in (canned_by_id[r["probe"]].get("reference") or {})]
        if stored:
            same_v = sum(r["status"] == ref["status"] for r, ref in stored)
            same_t = sum(r["text"] == ref["text"] for r, ref in stored)
            print(f"  vs the stored bf16 reference for {key!r}: same verdict {same_v}/{len(stored)}, identical text {same_t}/{len(stored)}")

    meta = {"type": "meta", "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "runtime": f"HF transformers, {dtype_name}, greedy",
            "featured": featured, "models": metas, "device": args.device,
            "validation": {"file": os.path.basename(args.validation), "probes": len(val), "species": n_species}}
    if args.limit:
        meta["limit"] = args.limit
    write_jsonl(out, [meta, *canned_rows])
    write_jsonl(val_out, [meta, *val_rows])
    print(f"[{time.time() - t_all:.0f}s] wrote {out} ({len(canned_rows)} responses) and {val_out} ({len(val_rows)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
