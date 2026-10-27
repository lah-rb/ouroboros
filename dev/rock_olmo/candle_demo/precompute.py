#!/usr/bin/env python3
"""Precompute the demo page's model responses as JSONL (rock venv; GPU by default).

For each --model, in order: every canned probe (probes.json) and every validation probe
(validation.json, the §22l T group: 60 trained species × bands>name, name>formula, name>bands),
greedy, at the probe's own max_new, without stop strings -- exactly as build_probes.py made its
bf16 references (probe_chains.generate: left-padded batches of 16, grouped by max_new) -- and
scored by demo_scoring.judge against the gold the probe file carries (demo_scoring.probe_gold: the
canned file's species, a validation probe's own gold; the record file only for the bands and lines).
The per-pair HIT rates over the validation set go in the meta line.

With --cue-model KEY, that model also runs the cue set (cue_probes.json, build_cue_probes.py):
raman>name (the sample's Raman block alone) and bands+lines>name (with its LIBS block) for every
trained species, the chain in §26's sample syntax since 2026-10-27. Its rows carry "set": "cues" and
probe ids "cues:<Species>:<pair>"; the meta line gets a "cue_set" block with the counts (bands_hit,
lines_hit, rescued = bands miss but bands+lines HIT, hurt = the reverse, both_miss, both_hit;
NEAR counts as not-HIT). --cue-only runs just the cue set and merges it into an existing --out,
leaving every other line as it was.

A canned formula -> name or bands -> name response for a species with polymorphs also carries
"candidates": the model's odds among the twins (log P(name + EOS | prompt) per polymorph, as
probe_notation scores whole names, normalised over them; demo_scoring.shares). The page shows
them under the answer: a formula alone cannot choose between calcite and aragonite.

Writes
  responses.jsonl             a meta line, then one response per canned probe × model, then the
                              cue rows (build_page.py inlines it; the page can also load it directly)
  responses.validation.jsonl  the same for the validation probes: the generations behind the rates

  cd dev/rock_olmo
  ./.venv/bin/python candle_demo/precompute.py \\
      --model "base=OLMo 2 1B base=base" \\
      --model "p23s1=p23 stage 1=p23-c7-xml2-s1-e164" \\
      --model "p23s2=p23 stage 2=<checkpoint dir or registry name>" \\
      --featured p23s2 --cue-model p23s2
  ./.venv/bin/python candle_demo/precompute.py --cue-only --cue-model p23s2 --batch 8   # add the cue set later
  python3 candle_demo/build_page.py

--model is KEY=LABEL=PATH; PATH is a checkpoint directory or a registry name (models.json, as
`registry.py resolve` reads it). The order of --model is the page's display order. --featured
defaults to the last model. With --cue-only, --model may be left out: the path is read from the
existing file's meta. On --device cpu the models run in float32 (slow; for checks):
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
from demo_scoring import DEMO_RECORDS, candidates, judge, judge_sample, polymorphs, probe_gold, shares, use_records  # noqa: E402  (the demo's accounting)
from probe_notation import whole_name_logprobs  # noqa: E402

#: canned pairs whose answers get the model's odds among the polymorphs (operator, 2026-10-27: a formula alone cannot
#: choose between calcite and aragonite, so the page shows how the model weighs the twins, and how the spectrum settles it)
ODDS_PAIRS = ("formula>name", "bands>name")


def polymorph_map(probes_file: str) -> dict:
    """{canned species: [polymorphs]}: the page's formula -> name scorer reads it from the meta line."""
    return {s["name"]: polymorphs(s["name"]) for s in json.load(open(probes_file, encoding="utf-8"))["species"]}

BATCH = 16  # probe_chains.generate's batch size: the same left padding as the references
DTYPES = {"bf16": torch.bfloat16, "fp32": torch.float32}
CUE_PAIRS = ("raman>name", "bands+lines>name")  # build_cue_probes.CUE_PAIRS: the Raman block alone, then with the LIBS block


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


def load(path: str, dtype_name: str, device: str):
    tok = AutoTokenizer.from_pretrained(path)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(path, dtype=DTYPES[dtype_name]).to(device).eval()
    return tok, model


def free(model, device: str) -> None:
    del model
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()


@torch.no_grad()
def generate(model, tok, prompts: list[str], device: str, max_new: int, batch: int, label: str = "") -> list[str]:
    """probe_chains.generate without the per-call model load (it is loaded once per model here)."""
    out = []
    t0 = time.time()
    for b in range(0, len(prompts), batch):
        enc = tok(prompts[b : b + batch], return_tensors="pt", padding=True).to(device)
        gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
        out += [tok.decode(r[enc["input_ids"].shape[1] :], skip_special_tokens=True) for r in gen]
        if label and (b // batch) % 50 == 49:
            print(f"  {label}: {len(out)}/{len(prompts)} ({time.time() - t0:.0f}s)", flush=True)
    return out


def run_set(model, tok, probes: list[dict], device: str, batch: int, label: str = "") -> dict[str, str]:
    """{probe id: generation}, grouped by max_new as build_probes.reference() grouped them."""
    texts = {}
    for max_new in sorted({p["max_new"] for p in probes}):
        sub = [p for p in probes if p["max_new"] == max_new]
        for p, text in zip(sub, generate(model, tok, [p["prompt"] for p in sub], device, max_new, batch, label)):
            texts[p["id"]] = text
    return texts


def run_cues(model, tok, key: str, cue: dict, device: str, batch: int) -> list[dict]:
    golds = {s["name"]: s for s in cue["species"]}
    texts = run_set(model, tok, cue["probes"], device, batch, label=f"{key} cue set")
    rows = []
    for p in cue["probes"]:
        ans, status = judge(p["pair"], texts[p["id"]], golds[p["species"]])
        rows.append({"type": "response", "set": "cues", "model": key, "probe": p["id"], "text": texts[p["id"]],
                     "answer": ans, "status": status})
    return rows


def cue_counts(rows: list[dict], cue: dict) -> dict:
    """bands_hit, lines_hit, rescued (bands miss, +lines HIT), hurt (the reverse), both_miss, both_hit."""
    probe = {p["id"]: p for p in cue["probes"]}
    hit = collections.defaultdict(dict)
    for r in rows:
        p = probe[r["probe"]]
        hit[p["species"]][p["pair"]] = r["status"] == "HIT"  # NEAR is not a HIT
    c = collections.Counter()
    for v in hit.values():
        if set(v) != set(CUE_PAIRS):
            continue
        b, ln = v[CUE_PAIRS[0]], v[CUE_PAIRS[1]]
        c["n"] += 1
        c["bands_hit"] += b
        c["lines_hit"] += ln
        c["rescued"] += ln and not b
        c["hurt"] += b and not ln
        c["both_miss"] += not (b or ln)
        c["both_hit"] += b and ln
    return {k: c[k] for k in ("n", "bands_hit", "lines_hit", "rescued", "hurt", "both_miss", "both_hit")}


def cue_block(key: str, rows: list[dict], cue: dict, cue_file: str, dtype_name: str, device: str, batch: int) -> dict:
    counts = cue_counts(rows, cue)
    n = counts.pop("n")
    return {"model": key, "file": os.path.basename(cue_file), "n_species": n, "counts": counts,
            "runtime": f"HF transformers, {dtype_name}, greedy", "device": device, "batch": batch,
            "built_at": time.strftime("%Y-%m-%dT%H:%M:%S")}


def print_cues(block: dict) -> None:
    c = block["counts"]
    print(f"  cue set ({block['n_species']} species): bands {c['bands_hit']}, bands+lines {c['lines_hit']}; "
          f"rescued {c['rescued']}, hurt {c['hurt']}, both miss {c['both_miss']}, both hit {c['both_hit']}")


def write_jsonl(path: str, rows: list[dict]) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        for o in rows:
            fh.write(json.dumps(o, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


#: % correct credit per verdict (operator, 2026-10-20): a NEAR is half a HIT
CREDIT = {"HIT": 1.0, "NEAR": 0.5, "MISS": 0.0}


def rate_block(rows: list[dict], probes: dict[str, dict]) -> dict:
    """{rates, counts, nears} per pair: rates are (HIT + NEAR/2) / n; counts are [HIT, n]; nears count the NEARs."""
    st = collections.defaultdict(list)
    for r in rows:
        st[probes[r["probe"]]["pair"]].append(r["status"])
    return {"rates": {pair: round(sum(CREDIT.get(x, 0.0) for x in v) / len(v), 4) for pair, v in st.items()},
            "counts": {pair: [v.count("HIT"), len(v)] for pair, v in st.items()},
            "nears": {pair: v.count("NEAR") for pair, v in st.items()}}


def by_pair(rows: list[dict], probes: dict[str, dict]) -> dict[str, list[bool]]:
    out = collections.defaultdict(list)
    for r in rows:
        out[probes[r["probe"]]["pair"]].append(r["status"] == "HIT")
    return out


def cue_only(args, dtype_name: str, out: str) -> int:
    """Run the cue set for --cue-model and merge it into the existing --out; nothing else changes."""
    if not os.path.exists(out):
        raise SystemExit(f"--cue-only merges into an existing file, and {out} does not exist")
    with open(out, encoding="utf-8") as fh:
        lines = [json.loads(line) for line in fh if line.strip()]
    meta = lines[0]
    if meta.get("type") != "meta":
        raise SystemExit(f"{out}: line 1 is not the meta line")
    known = {m["key"]: m for m in meta.get("models") or []}
    if args.cue_model not in known:
        raise SystemExit(f"--cue-model {args.cue_model!r} is not in {out}'s models {list(known)}")
    spec = next((m for m in args.model if m["key"] == args.cue_model), None)
    path = resolve(spec["source"]) if spec else known[args.cue_model].get("path") or resolve(known[args.cue_model]["source"])
    cue = json.load(open(args.cue_probes, encoding="utf-8"))
    if args.limit:
        cue["probes"] = cue["probes"][: args.limit]
    t0 = time.time()
    tok, model = load(path, dtype_name, args.device)
    rows = run_cues(model, tok, args.cue_model, cue, args.device, args.batch)
    free(model, args.device)
    meta["cue_set"] = cue_block(args.cue_model, rows, cue, args.cue_probes, dtype_name, args.device, args.batch)
    if args.limit:
        meta["cue_set"]["limit"] = args.limit
    kept = [o for o in lines[1:] if o.get("set") != "cues"]
    write_jsonl(out, [meta, *kept, *rows])
    print(f"[{time.time() - t0:.0f}s] {args.cue_model} <- {path}")
    print_cues(meta["cue_set"])
    print(f"merged {len(rows)} cue rows into {out} (kept {len(kept)} other responses)")
    return 0


def rescore(args, out: str) -> int:
    """Re-judge every stored generation (canned, validation, cue rows) with the current scorer and recompute the
    meta's rates and cue counts. No model runs. Added 2026-10-20, when the name scorer stopped cutting names at "("."""
    val_out = (out[: -len(".jsonl")] if out.endswith(".jsonl") else out) + ".validation.jsonl"
    canned_doc = json.load(open(args.probes, encoding="utf-8"))
    probes = {p["id"]: p for p in canned_doc["probes"]}
    canned_species = {s["name"]: s for s in canned_doc.get("species", [])}
    species_for = {p["id"]: canned_species for p in canned_doc["probes"]}  # a validation probe carries its own gold
    probes.update({p["id"]: p for p in json.load(open(args.validation, encoding="utf-8"))["probes"]})
    cue = json.load(open(args.cue_probes, encoding="utf-8")) if os.path.exists(args.cue_probes) else {"species": [], "probes": []}
    cue_gold = {s["name"]: s for s in cue["species"]}
    probes.update({p["id"]: p for p in cue["probes"]})
    sdoc = json.load(open(args.sample_probes, encoding="utf-8")) if os.path.exists(args.sample_probes) else {"samples": [], "probes": []}
    samples_by_id = {s["id"]: s for s in sdoc["samples"]}
    probes.update({p["id"]: p for p in sdoc["probes"]})
    changed = collections.Counter()

    def rejudge(rows: list[dict]) -> None:
        for r in rows:
            p = probes[r["probe"]]
            if r.get("set") == "samples":
                ans, status, r["detail"] = judge_sample(p["pair"], r["text"], samples_by_id[p["sample"]], p.get("k"))
                if status != r["status"]:
                    changed[(r["model"], "samples", p["pair"], f"{r['status']}->{status}")] += 1
                r["answer"], r["status"] = ans, status
                continue
            g = cue_gold[p["species"]] if r.get("set") == "cues" else probe_gold(p, species_for.get(r["probe"], {}), gold(p["species"]))
            ans, status = judge(p["pair"], r["text"], g)
            if status != r["status"]:
                changed[(r["model"], r.get("set") or "main", p["pair"], f"{r['status']}->{status}")] += 1
            r["answer"], r["status"] = ans, status

    files = {}
    for path in (out, val_out):
        if os.path.exists(path):
            with open(path, encoding="utf-8") as fh:
                files[path] = [json.loads(line) for line in fh if line.strip()]
    for rows in files.values():
        rejudge(rows[1:])
    if val_out in files:
        val_rows = files[val_out][1:]
        for m in files[out][0]["models"]:
            m.update(rate_block([r for r in val_rows if r["model"] == m["key"]], probes))
        files[val_out][0]["models"] = files[out][0]["models"]
    meta = files[out][0]
    meta["polymorphs"] = polymorph_map(args.probes)
    meta["scoring"] = "demo_scoring.py (2026-10-20); rates credit a NEAR as half a HIT"
    if meta.get("cue_set"):
        c = cue_counts([r for r in files[out][1:] if r.get("set") == "cues"], cue)
        c.pop("n")
        meta["cue_set"]["counts"] = c
    for path, rows in files.items():
        rows[0]["rescored_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        write_jsonl(path, rows)
    for k, v in sorted(changed.items()):
        print(f"  {k}: {v}")
    for m in meta["models"]:
        print(f"  {m['key']}: " + ", ".join(f"{pair} {a}/{b} HIT + {m['nears'][pair]} NEAR = {100 * m['rates'][pair]:.1f} %"
                                           for pair, (a, b) in m["counts"].items()))
    if meta.get("cue_set"):
        print_cues(meta["cue_set"])
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", action="append", type=model_spec, default=[], metavar="KEY=LABEL=PATH",
                    help="repeatable; the order is the page's display order")
    ap.add_argument("--featured", help="the model the page highlights (default: the last --model)")
    ap.add_argument("--device", default="cuda:0", help="cuda:0 (default) or cpu")
    ap.add_argument("--dtype", choices=("auto", "bf16", "fp32"), default="auto", help="auto: bf16 on CUDA, fp32 on CPU")
    ap.add_argument("--batch", type=int, default=BATCH, help=f"generation batch (default {BATCH}, the references' padding)")
    ap.add_argument("--probes", default=os.path.join(HERE, "probes.json"), help="canned probes")
    ap.add_argument("--validation", default=os.path.join(HERE, "validation.json"), help="the rate set")
    ap.add_argument("--cue-model", help="also run the cue set (bands vs bands+lines) for this model key")
    ap.add_argument("--cue-probes", default=os.path.join(HERE, "cue_probes.json"), help="the cue set (build_cue_probes.py)")
    ap.add_argument("--cue-only", action="store_true", help="only the cue set, merged into the existing --out")
    ap.add_argument("--out", help="default responses.jsonl here (responses.debug.jsonl with --limit)")
    ap.add_argument("--limit", type=int, default=0, help="debug: only the first N probes of each set")
    ap.add_argument("--rescore", action="store_true", help="re-judge the stored generations in --out (and its "
                    ".validation.jsonl) with the current scorer; no model runs")
    ap.add_argument("--records", default=DEMO_RECORDS, help="the record file behind the probe files (bands, lines, the polymorph "
                    "table; default demo_scoring.DEMO_RECORDS)")
    ap.add_argument("--sample-probes", default=os.path.join(HERE, "sample_probes.json"),
                    help="§26's sample probes (build_sample_probes.py); every model runs them when the file exists")
    ap.add_argument("--no-samples", action="store_true", help="skip the sample probes")
    args = ap.parse_args()
    use_records(args.records)

    dtype_name = args.dtype if args.dtype != "auto" else ("bf16" if args.device.startswith("cuda") else "fp32")
    out = args.out or os.path.join(HERE, "responses.debug.jsonl" if args.limit else "responses.jsonl")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    if args.rescore:
        return rescore(args, out)
    if args.cue_only:
        if not args.cue_model:
            raise SystemExit("--cue-only needs --cue-model")
        return cue_only(args, dtype_name, out)
    if not args.model:
        raise SystemExit("give at least one --model KEY=LABEL=PATH")

    keys = [m["key"] for m in args.model]
    if len(set(keys)) != len(keys):
        raise SystemExit(f"duplicate model keys: {keys}")
    featured = args.featured or keys[-1]
    if featured not in keys:
        raise SystemExit(f"--featured {featured!r} is not one of {keys}")
    if args.cue_model and args.cue_model not in keys:
        raise SystemExit(f"--cue-model {args.cue_model!r} is not one of {keys}")
    val_out = (out[: -len(".jsonl")] if out.endswith(".jsonl") else out) + ".validation.jsonl"
    paths = {m["key"]: resolve(m["source"]) for m in args.model}  # fail before any model loads

    canned_doc = json.load(open(args.probes, encoding="utf-8"))
    canned = canned_doc["probes"]
    canned_species = {s["name"]: s for s in canned_doc.get("species", [])}  # the canned file's own gold (its formulas)
    val = json.load(open(args.validation, encoding="utf-8"))["probes"]
    cue = json.load(open(args.cue_probes, encoding="utf-8")) if args.cue_model else None
    sdoc = json.load(open(args.sample_probes, encoding="utf-8")) if not args.no_samples and os.path.exists(args.sample_probes) else None
    sprobes = sdoc["probes"] if sdoc else []
    samples_by_id = {s["id"]: s for s in sdoc["samples"]} if sdoc else {}
    if args.limit:
        canned, val, sprobes = canned[: args.limit], val[: args.limit], sprobes[: args.limit]
        if cue:
            cue["probes"] = cue["probes"][: args.limit]
    canned_by_id = {p["id"]: p for p in canned}
    val_by_id = {p["id"]: p for p in val}
    n_species = len({p["species"] for p in val})
    with open(pc.RECORDS, encoding="utf-8") as fh:  # every record species: a non-twin answer joins the odds only if it is one
        records = json.load(fh)
    known_species = {r["species"] for g in ("trained", "untouched") for r in records.get(g, [])}

    t_all = time.time()
    canned_rows, val_rows, cue_rows, sample_rows, metas, cue_meta = [], [], [], [], [], None
    sample_meta = {"file": os.path.basename(args.sample_probes), "n_samples": len(samples_by_id), "n_probes": len(sprobes), "per_model": {}} if sprobes else None
    for m in args.model:
        key, path = m["key"], paths[m["key"]]
        t0 = time.time()
        tok, model = load(path, dtype_name, args.device)
        drift = [p["id"] for p in canned + val if p.get("ids") and tok(p["prompt"])["input_ids"] != p["ids"]]
        if drift:
            print(f"WARNING {key}: {len(drift)} prompts tokenize differently from the stored ids, e.g. {drift[:3]}")
        mine = {}
        for name, probes, sink in (("canned", canned, canned_rows), ("validation", val, val_rows)):
            texts = run_set(model, tok, probes, args.device, args.batch)
            mine[name] = []
            for p in probes:
                ans, status = judge(p["pair"], texts[p["id"]], probe_gold(p, canned_species if name == "canned" else {}, gold(p["species"])))
                row = {"type": "response", "model": key, "probe": p["id"], "text": texts[p["id"]],
                       "answer": ans, "status": status}
                sink.append(row)
                mine[name].append(row)
        odds = [(r, canned_by_id[r["probe"]]) for r in mine["canned"]
                if canned_by_id[r["probe"]]["pair"] in ODDS_PAIRS and polymorphs(canned_by_id[r["probe"]]["species"])]
        if odds:  # log P(name + EOS | prompt) per polymorph, as probe_notation scores whole names; normalised over the twins
            # (plus the model's own answer when it named another record species, so the odds say how far the twins trail it)
            jobs = [(r, p, name) for r, p in odds
                    for name in candidates(p["species"]) + ([r["answer"]] if r["answer"] in known_species and r["answer"] not in candidates(p["species"]) else [])]
            lps = whole_name_logprobs(model, tok, [p["prompt"] for _, p, _ in jobs], [n for _, _, n in jobs], args.device)
            per = collections.defaultdict(dict)
            for (r, _, name), (lp, _) in zip(jobs, lps):
                per[r["probe"]][name] = lp
            for r, _ in odds:
                r["candidates"] = shares(per[r["probe"]])
        if sprobes:  # §26's samples: the chain and the forced groups (demo_scoring.judge_sample)
            texts = run_set(model, tok, sprobes, args.device, args.batch, label=f"{key} samples")
            tally = collections.defaultdict(collections.Counter)
            for p in sprobes:
                ans, status, detail = judge_sample(p["pair"], texts[p["id"]], samples_by_id[p["sample"]], p.get("k"))
                sample_rows.append({"type": "response", "set": "samples", "model": key, "probe": p["id"], "text": texts[p["id"]],
                                    "answer": ans, "status": status, "detail": detail})
                tally[p["pair"]][status] += 1
            sample_meta["per_model"][key] = {pair: {s: c[s] for s in ("HIT", "NEAR", "MISS")} for pair, c in tally.items()}
        if key == args.cue_model:
            cue_rows = run_cues(model, tok, key, cue, args.device, args.batch)
            cue_meta = cue_block(key, cue_rows, cue, args.cue_probes, dtype_name, args.device, args.batch)
        free(model, args.device)

        hits = by_pair(mine["validation"], val_by_id)
        metas.append({"key": key, "label": m["label"], "source": m["source"], "path": path,
                      **rate_block(mine["validation"], val_by_id), "n_species": n_species})
        canned_hits = by_pair(mine["canned"], canned_by_id)
        print(f"[{time.time() - t0:.0f}s] {key} ({m['label']}) <- {path}")
        print("  validation: " + ", ".join(f"{pair} {sum(v)}/{len(v)}" for pair, v in hits.items()))
        print("  canned:     " + ", ".join(f"{pair} {sum(v)}/{len(v)}" for pair, v in canned_hits.items()))
        if sprobes:
            print("  samples:    " + ", ".join(f"{pair} HIT {c['HIT']} NEAR {c['NEAR']} MISS {c['MISS']}"
                                               for pair, c in sample_meta["per_model"][key].items()))
        stored = [(r, canned_by_id[r["probe"]]["reference"][key]) for r in mine["canned"]
                  if key in (canned_by_id[r["probe"]].get("reference") or {})]
        if stored:
            same_v = sum(r["status"] == ref["status"] for r, ref in stored)
            same_t = sum(r["text"] == ref["text"] for r, ref in stored)
            print(f"  vs the stored bf16 reference for {key!r}: same verdict {same_v}/{len(stored)}, identical text {same_t}/{len(stored)}")
        if key == args.cue_model:
            print_cues(cue_meta)

    meta = {"type": "meta", "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "runtime": f"HF transformers, {dtype_name}, greedy",
            "featured": featured, "models": metas, "device": args.device,
            "validation": {"file": os.path.basename(args.validation), "probes": len(val), "species": n_species}}
    meta["polymorphs"] = polymorph_map(args.probes)
    meta["scoring"] = "demo_scoring.py (2026-10-20); rates credit a NEAR as half a HIT"
    if sample_meta:
        meta["samples"] = sample_meta
    if cue_meta:
        meta["cue_set"] = cue_meta
    if args.limit:
        meta["limit"] = args.limit
    write_jsonl(out, [meta, *canned_rows, *sample_rows, *cue_rows])
    write_jsonl(val_out, [meta, *val_rows])
    print(f"[{time.time() - t_all:.0f}s] wrote {out} ({len(canned_rows)} responses, {len(cue_rows)} cue rows) "
          f"and {val_out} ({len(val_rows)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
