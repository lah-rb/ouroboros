#!/usr/bin/env python3
"""Pool -> batched config migration (2026-12-01). The operator: "Batched mode is the replacement for pooling, so we
should migrate the configs. The one issue was with hybrid models; however, this has been fixed for a while."

Exact-text edits, each with a dated comment, so the diff reads as the decision it is. Classes (GGUF facts from
dev/llama_bindings/gguf_facts.py, strategies from dev/caching/FEATURE_MATRIX.md and HYBRID.md):

  resident (S2) -> batched (S3): the resident flags already hold; add decode_mode: batched (hy3 / mistral are dense,
                                 so the swa_full flag batched requires is free there)
  hybrid (GDN / DeltaNet)     -> cache_strategy: hybrid_batched (S4); pool-size children keep their total KV
                                 (seats x the old per-instance window)
  OCR                         -> paddle (no SWA, M-RoPE: the batched gate admits it) S3, vision_path handler kept
                                 (fork) until its A/B; ovis is qwen35, a hybrid -> S4
  stays on pool (recorded)    -> gemma-4-12b-3060 (+vl): full-size SWA KV ~33 GB at 49k on a 12 GB card;
                                 deepseek-v4-flash, step37: their notes (swa_full cost; can_shift False) and their
                                 models are absent from the Mac

    python dev/llama_bindings/migrate_pool_configs.py [--check]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

CFG = Path(__file__).resolve().parents[2] / "llmvp" / "configs"
NOTE = "# 2026-12-01: batched replaces pool (operator); dev/llama_bindings/RESULTS.md, M3c."

# file -> [(old, new), ...]; every old must occur exactly once
EDITS: dict[str, list[tuple[str, str]]] = {
    "devstral-2-small-24b.yaml": [("\nresources:\n", f"\nresources:\n  {NOTE}\n  decode_mode: batched\n")],
    "gemma-4-31b.yaml": [("\ncache_strategy: resident\n", f"\n{NOTE}\ncache_strategy: batched\n")],
    "gpt-oss-120b-a5/gpt-oss-120b-a5.yaml": [("\nresources:\n", f"\nresources:\n  {NOTE}\n  decode_mode: batched\n")],
    "hy3-reap-200b-a21.yaml": [
        ("  swa_full: false          # dense attention, 81 layers — no SWA to make full\n",
         "  # dense attention, 81 layers — no SWA layers, so full-size costs nothing; batched requires the flag\n"
         "  swa_full: true\n"),
        ("\n  decode_mode: pool\n", f"\n  {NOTE}\n  decode_mode: batched\n"),
    ],
    "laguna-xs-2.1.yaml": [("\n  decode_mode: pool\n", f"\n  {NOTE}\n  decode_mode: batched\n")],
    "mistral-medium-3.5-128b.yaml": [
        ("\n  kv_unified: true\n",
         "\n  kv_unified: true\n  # resident with swa_full false was correct only without SWA layers (dense); the flag is then free\n"
         "  # and batched requires it. Re-check with the kv preflight when the model is back on the Mac.\n"
         "  swa_full: true\n"),
        ("\nresources:\n", f"\nresources:\n  {NOTE}\n  decode_mode: batched\n"),
    ],
    "muse-glimmer-30b/muse-glimmer-30b.yaml": [("\nresources:\n", f"\nresources:\n  {NOTE}\n  decode_mode: batched\n")],
    "muse-glimmer-30b/muse-glimmer-30b-mac.yaml": [
        ("\nresources:\n", f"\nresources:\n  {NOTE}\n  decode_mode: batched\n")],
    "olmo-3.1-32b/olmo-3.1-32b.yaml": [("\nresources:\n", f"\nresources:\n  {NOTE}\n  decode_mode: batched\n")],
    # hybrids
    "qwen3-next-80b-a3/qwen3-next-80b-a3.yaml": [
        ("\n  resident_seq_cache: true\n",
         "\n  # hybrid (DeltaNet): S4 -- sessions full-replay; the resident cache's features (the coder's flow\n"
         "  # cache and snapshots) are surgery recurrent state refuses (dev/caching/HYBRID.md)\n"
         "  resident_seq_cache: false\n"),
        ("\nmodel:\n", f"\n{NOTE}\ncache_strategy: hybrid_batched\nmodel:\n"),
    ],
    "qwen3-next-80b-a3/qwen3-next-80b-a3-pool.yaml": [
        ("  n_ctx: 65536\n", "  # was 4 pool instances x 65,536; one shared pool of the same total cells\n  n_ctx: 262144\n"),
        ("\n  decode_mode: pool\n", f"\n  {NOTE}\n  decode_mode: batched\n"),
    ],
    "qwen3.5-122b-a10.yaml": [("\nmodel:\n", f"\n{NOTE}\ncache_strategy: hybrid_batched\nmodel:\n")],
    "qwen3.6-35b-a3.yaml": [("\nmodel:\n", f"\n{NOTE}\ncache_strategy: hybrid_batched\nmodel:\n")],
    "qwen3.8-27b/qwen3.8-27b.yaml": [("\nmodel:\n", f"\n{NOTE}\ncache_strategy: hybrid_batched\nmodel:\n")],
    "qwen3.8-27b/qwen3.8-27b-vision.yaml": [("\nmodel:\n", f"\n{NOTE}\ncache_strategy: hybrid_batched\nmodel:\n")],
    "qwen3.8-27b/qwen3.8-27b-cuda-translate.yaml": [("\n  decode_mode: pool\n", f"\n  {NOTE}\n  decode_mode: batched\n")],
    "qwen3.8-flash-next-177b-a6-apex/qwen3.8-flash-next-177b-a6-apex.yaml": [
        ("\ncache_strategy: replay\n", f"\n{NOTE}\ncache_strategy: hybrid_batched\n")],
    "qwen3.5-9b-3060/qwen3.5-9b-3060.yaml": [("\ncache_strategy: replay\n", f"\n{NOTE}\ncache_strategy: hybrid_batched\n")],
    "qwen3.5-9b-3060/qwen3.5-9b-3060-pool2.yaml": [
        ("  n_ctx: 24576\n", "  # was 2 pool instances x 24,576; one shared pool of the same total cells\n  n_ctx: 49152\n"),
        ("\n  decode_mode: pool\n", f"\n  {NOTE}\n  decode_mode: batched\n"),
    ],
    "qwen3.5-9b-3060/qwen3.5-9b-3060-pool3.yaml": [
        ("  n_ctx: 24576\n", "  # was 3 pool instances x 24,576; one shared pool of the same total cells\n  n_ctx: 73728\n"),
        ("\n  decode_mode: pool\n", f"\n  {NOTE}\n  decode_mode: batched\n"),
    ],
    "ovis-ocr2/ovis-ocr2.yaml": [
        ('\n  decode_mode: "pool"\n', "\n"),
        ("\nmodel:\n", f"\n{NOTE} OvisOCR2 is qwen35 (a GDN hybrid): S4.\ncache_strategy: hybrid_batched\nmodel:\n"),
    ],
    # OCR, not hybrid
    "paddle-ocr-vl/paddle-ocr-vl.yaml": [
        ('\n  decode_mode: "pool"\n', "\n"),
        ("\nmodel:\n", f"\n{NOTE} paddleocr: no SWA, M-RoPE (the batched gate admits it,\n"
                       "# dev/OCR_LANE_2026-08-29.md). vision_path stays handler (fork) until the A/B on real crops.\n"
                       "cache_strategy: batched\nmodel:\n  swa_full: true  # no SWA layers: free; batched requires it\n"),
    ],
    # stays on pool, recorded
    "gemma-4-12b-3060/gemma-4-12b-3060.yaml": [
        ("\ncache_strategy: replay\n",
         "\n# 2026-12-01: STAYS ON POOL (the fork) while batched replaces pool elsewhere. Batched requires swa_full,\n"
         "# and gemma-4-12b's 40 sliding-window layers at full size cost ~0.67 MB/token: ~33 GB of KV at this\n"
         "# n_ctx on a 12 GB card (dev/llama_bindings/RESULTS.md, M3c). Needs a windowed batched profile or a\n"
         "# much smaller n_ctx; the operator's call.\n"
         "cache_strategy: replay\n")],
    "deepseek-v4-flash.yaml": [
        ("\n  decode_mode: pool\n",
         "\n  # 2026-12-01: STAYS ON POOL: batched requires swa_full (decode_mode_note), and the model is absent from\n"
         "  # the Mac; size swa_full from its GGUF header when it returns (dev/llama_bindings/RESULTS.md, M3c).\n"
         "  decode_mode: pool\n")],
    "step37-flash-196b-a11.yaml": [
        ("\nresources:\n",
         "\n# 2026-12-01: STAYS ON POOL: memory_can_shift() is False on this (non-hybrid) model, so the resident cache\n"
         "# batched requires is refused at load; the model is also absent from the Mac (dev/llama_bindings/RESULTS.md).\n"
         "resources:\n")],
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="verify every edit applies, write nothing")
    a = ap.parse_args()
    bad = []
    out = {}
    for rel, edits in EDITS.items():
        p = CFG / rel
        s = p.read_text()
        if NOTE in s or "STAYS ON POOL" in s:
            bad.append(f"{rel}: already migrated")
            continue
        for old, new in edits:
            n = s.count(old)
            if n != 1:
                bad.append(f"{rel}: {n} matches for {old[:50]!r}")
                break
            s = s.replace(old, new, 1)
        out[rel] = s
    if bad:
        print("\n".join(bad))
        sys.exit(1)
    if not a.check:
        for rel, s in out.items():
            (CFG / rel).write_text(s)
    print(f"{'checked' if a.check else 'migrated'} {len(out)} configs")


if __name__ == "__main__":
    main()
