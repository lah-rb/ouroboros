#!/usr/bin/env python3
"""Does a larger shared KV pool let the Mac review several big documents at once? (operator, 2026-10-15)

The Mac serves qwen3-next-80b-a3-batched: 8 seats in one context over ONE shared pool of n_ctx cells. At
262,144 cells the pool held one 120-180k-token curate review at a time (a second was refused "cannot fit
the KV pool"). This sends real curate-sized prompts -- cut theses from the review queue, trimmed by the
Mac's own tokenizer -- first ONE alone, then N at once, and records per-request latency, the aggregate
prefill rate, and whether every request was admitted. Stateless completions, nothing booked.

    python dev/mac_pool_streams_test.py [--n 4] [--tokens 140000] [--endpoint http://192.168.1.209:8008/graphql]
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import time
import urllib.request

WS = os.path.expanduser("~/corpora/ouroboros-spectra")
# cut theses waiting for a large seat (2026-10-15), all Latin-script
DOCS = (
    "doi_10.1522_17773284",
    "doi_10.5445_ir_1000151855",
    "doi_10.70675_e5cd6f51z2278z4ae6z9b57zbdf932f73277",
    "title_high_resolution_x_ray_scattering_studies_of_charge_ordering_in_highly_correlated",
    "title_physicochemical_study_of_a_new_family_of_calcium_mixed_ortho__and_pyrophosphates",
    "title_geochemistry_of_volcanic_rocks_from_the_sunda_arc",
)
ASK = (
    "You are reviewing a scientific document for a spectroscopy corpus. In five bullet points, list the "
    "named materials it reports measured spectra or compositions for, and the techniques used.\n\n"
)


def gql(endpoint: str, query: str, variables: dict, timeout: float) -> dict:
    req = urllib.request.Request(endpoint, data=json.dumps({"query": query, "variables": variables}).encode(),
                                 headers={"content-type": "application/json"})  # fmt: skip
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def capacity(endpoint: str) -> dict:
    d = gql(endpoint, "{ health { capacity { seatsTotal freeCells kvPoolTokens nCtxSeq } } }", {}, 30)
    return ((d.get("data") or {}).get("health") or {}).get("capacity") or {}


def sized_prompt(endpoint: str, key: str, target: int) -> tuple[str, int]:
    """The document trimmed (by the Mac's own token count) to about `target` tokens."""
    for name in (f"{key}.en.md", f"{key}.md"):
        p = os.path.join(WS, "databank", "markdown", name)
        if os.path.exists(p):
            text = open(p, encoding="utf-8", errors="replace").read()
            break
    else:
        raise FileNotFoundError(key)
    q = "query T($t: [String!]!) { tokenCount(texts: $t) { counts error } }"
    n = gql(endpoint, q, {"t": [ASK + text]}, 300)["data"]["tokenCount"]["counts"][0]
    if n > target:
        text = text[: int(len(text) * target / n)]
        n = gql(endpoint, q, {"t": [ASK + text]}, 300)["data"]["tokenCount"]["counts"][0]
    return ASK + text, n


def complete(endpoint: str, prompt: str) -> dict:
    q = "query C($r: CompletionRequest!) { completion(request: $r) { text } }"
    t0 = time.time()
    try:
        d = gql(endpoint, q, {"r": {"prompt": prompt, "maxTokens": 256, "temperature": 0}}, 3600)
        err = json.dumps(d.get("errors"))[:300] if d.get("errors") else ""
        text = (((d.get("data") or {}).get("completion") or {}).get("text")) or ""
    except Exception as e:  # noqa: BLE001 -- a refusal or timeout is a result here
        err, text = f"{type(e).__name__}: {e}"[:300], ""
    return {"seconds": round(time.time() - t0, 1), "error": err, "chars_out": len(text)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", default="http://192.168.1.209:8008/graphql")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--tokens", type=int, default=140_000)
    a = ap.parse_args()
    cap0 = capacity(a.endpoint)
    print("capacity before:", cap0, flush=True)
    prompts = [sized_prompt(a.endpoint, k, a.tokens) for k in DOCS[: a.n]]
    print("prompt tokens:", [n for _, n in prompts], flush=True)

    single = complete(a.endpoint, prompts[0][0])
    single["tokens"] = prompts[0][1]
    print("ONE stream:", single, flush=True)

    t0 = time.time()
    samples = []
    with cf.ThreadPoolExecutor(max_workers=a.n) as ex:
        futs = [ex.submit(complete, a.endpoint, p) for p, _ in prompts]
        while not all(f.done() for f in futs):
            try:
                samples.append({"t": round(time.time() - t0), **capacity(a.endpoint)})
            except Exception:  # noqa: BLE001
                pass
            time.sleep(15)
        many = [f.result() for f in futs]
    wall = time.time() - t0
    for r, (_, n) in zip(many, prompts):
        r["tokens"] = n
    total_tokens = sum(n for _, n in prompts)
    out = {
        "n": a.n, "capacity_before": cap0, "single": single,
        "concurrent": many, "concurrent_wall_s": round(wall, 1),
        "admitted_all": all(not r["error"] for r in many),
        "min_free_cells": min((s.get("freeCells", 0) for s in samples), default=None),
        "prefill_tok_s_single": round(single["tokens"] / single["seconds"], 1) if single["seconds"] else None,
        "prefill_tok_s_aggregate": round(total_tokens / wall, 1) if wall else None,
        "samples": samples,
    }  # fmt: skip
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "caching", "results",
                        f"mac_pool_streams_{time.strftime('%Y%m%d_%H%M%S')}.json")  # fmt: skip
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "samples"}, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
