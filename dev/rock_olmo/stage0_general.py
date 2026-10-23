#!/usr/bin/env python3
"""The plain stream of §24e's general-mixing arm: Dolmino's own stage-2 mix, not three of its sources (rock venv).

WHY. §24c's hot run drifted on plain text (+0.041 nats in 1,500 steps), as s0 did, with the same data: 90 % of
the documents rearranged, and the 10 % left plain drawn from pes2o / wiki / dclm only. OLMo 2 1B was annealing
on dolmino-mix-1124 at step 17000, and that mix is half something else: FLAN, math, Stack Exchange. §24e keeps
the FIM stream as it is and makes the plain stream the mix the model was on, in the 50 B mix's proportions
(dataset README, "Mix Compositions"):

    DCLM 47.2 | FLAN 16.6 | pes2o 5.85 | Wiki 7.11 | StackExchange 2.45 | math 20.8

math split by its sources' token counts (TinyGSM-MIND 6.48 B, MathCoder2 3.87 B, TuluMath 230 M, Metamath 84.2 M,
DolminoSynthMath 28.7 M, GSM8K 2.74 M; CodeSearchNet's 1.78 M left out).

HOW. Budgets are chars / 4, as fim_transform's are. pes2o / wiki / dclm read the head of shards stage 0 did not
use (the shards are shuffled); the rest are read whole and sampled. Stage 0's conventions hold: --clip chars per
document; no document from stage 0's docs or the replay files (by id and first-2000-char hash), so val-plain and
val-replay stay unseen. Every row is plain/<name>, val false: the arm reuses stage 0's val sets.

  ./.venv/bin/python stage0_general.py --out ~/corpora/rock-olmo-training/v6/stage0_general/docs --tokens 40000000
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random

from fim_transform import CHARS_PER_TOKEN, _text_hash, iter_docs, load_exclusions

TR = os.path.expanduser("~/corpora/rock-olmo-training")
RAW = f"{TR}/v4/replay/raw/data"
MATH_TOKENS = {"tinygsm": 6.48e9, "mathcoder2": 3.87e9, "tulu": 230e6, "metamath": 84.2e6, "synth": 28.7e6, "gsm8k": 2.74e6}
MIX = {"dclm": 47.2, "flan": 16.6, "pes2o": 5.85, "wiki": 7.11, "stackexchange": 2.45} | {
    f"math_{k}": 20.8 * v / sum(MATH_TOKENS.values()) for k, v in MATH_TOKENS.items()
}
# (paths, mode): "head" reads in order (a shuffled shard), "sample" reads everything and draws at random
SOURCES = {
    "dclm": ([f"{RAW}/dclm/0245/dclm-0000.json.zst"], "head"),
    "pes2o": ([f"{RAW}/pes2o/pes2o-0023.json.gz"], "head"),
    "wiki": ([f"{RAW}/wiki/wiki-0000.json.gz"], "head"),
    "flan": ([f"{RAW}/flan/tulu_flan-0000.json.gz"], "sample"),
    "stackexchange": ([f"{RAW}/stackexchange/stackexchange-0000.json.gz"], "sample"),
    "math_tinygsm": (sorted(glob.glob(f"{RAW}/math/tinyGSM-MIND/*/*.jsonl.gz")), "sample"),
    "math_mathcoder2": (sorted(glob.glob(f"{RAW}/math/mathcoder2-synthmath/**/*.jsonl", recursive=True)), "sample"),
    "math_tulu": (sorted(glob.glob(f"{RAW}/math/tulu_math/*/*.jsonl")), "sample"),
    "math_metamath": ([f"{RAW}/math/metamath-owmfilter/0000.jsonl.gz"], "sample"),
    "math_synth": (sorted(glob.glob(f"{RAW}/math/dolmino_math_synth/**/*.jsonl", recursive=True)), "sample"),
    "math_gsm8k": ([f"{RAW}/math/gsm8k/main/train/0.jsonl.zst"], "sample"),
}
EXCLUDE = [f"{TR}/v4/replay/replay.jsonl", f"{TR}/v7/replay_combined.jsonl", *sorted(glob.glob(f"{TR}/v6/stage0/docs/*.jsonl"))]


def candidates(name: str, paths: list[str], min_chars: int, clip: int, ex_ids: set, ex_hashes: set, stats: dict):
    for path in paths:
        for i, d in enumerate(iter_docs(path)):
            text = (d.get("text") or "").strip()
            if len(text) < min_chars:
                continue
            did = str(d.get("id") or f"{os.path.basename(path)}:{i}")
            subset = name.split("_")[-1] if name.startswith("math_") else name
            if (subset, did) in ex_ids or _text_hash(text) in ex_hashes:
                stats["excluded"] += 1
                continue
            yield {
                "doc_id": f"{name}-{did}",
                "source": f"plain/{name}",
                "text": text[:clip],
                "license": "ODC-BY",
                "provenance": {"subset": name, "shard": os.path.relpath(path, RAW), "id": did, "mode": "plain"},
                "val": False,
            }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokens", type=int, default=40_000_000, help="the whole stream's budget (chars / 4)")
    ap.add_argument("--clip", type=int, default=8000)
    ap.add_argument("--min-chars", type=int, default=20, help="drop near-empty rows (math rows run 50-500 chars)")
    ap.add_argument("--seed", type=int, default=20261022)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    os.makedirs(a.out, exist_ok=True)
    ex_ids, ex_hashes = load_exclusions(EXCLUDE)
    print(f"exclusions: {len(ex_ids):,} ids, {len(ex_hashes):,} hashes", flush=True)
    total_share = sum(MIX.values())
    manifest = {"mix_percent": MIX, "tokens": a.tokens, "clip": a.clip, "min_chars": a.min_chars, "seed": a.seed,
                "exclude": EXCLUDE, "sources": {}}  # fmt: skip
    for name, (paths, mode) in SOURCES.items():
        if not paths:
            raise SystemExit(f"{name}: no input files")
        want = a.tokens * MIX[name] / total_share * CHARS_PER_TOKEN
        st = {"excluded": 0, "docs": 0, "chars": 0, "mode": mode, "paths": [os.path.relpath(p, RAW) for p in paths]}
        it = candidates(name, paths, a.min_chars, a.clip, ex_ids, ex_hashes, st)
        if mode == "sample":
            pool = list(it)
            rng.shuffle(pool)
            st["available_docs"] = len(pool)
            it = iter(pool)
        with open(os.path.join(a.out, f"{name}.jsonl"), "w", encoding="utf-8") as fh:
            for row in it:
                if st["chars"] >= want:
                    break
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                st["docs"] += 1
                st["chars"] += len(row["text"])
        st["want_chars"] = int(want)
        st["est_tokens"] = int(st["chars"] / CHARS_PER_TOKEN)
        if st["chars"] < 0.95 * want:
            print(f"WARNING {name}: {st['chars']:,} chars of {int(want):,} wanted (inputs exhausted)", flush=True)
        manifest["sources"][name] = st
        print(f"{name:16s} {mode:6s} docs {st['docs']:7,d} ~{st['est_tokens'] / 1e6:6.2f} M tokens "
              f"(want {want / CHARS_PER_TOKEN / 1e6:.2f} M; excluded {st['excluded']})", flush=True)  # fmt: skip
    json.dump(manifest, open(os.path.join(a.out, "general_manifest.json"), "w"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
