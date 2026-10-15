# MoE expert streaming: experiment notes

The question (operator, 2026-10-14) is whether this machine can run MoE models far larger than VRAM plus RAM by streaming routed experts from NVMe. The approach is llama.cpp PR #25294 (`--moe-stream`, `--moe-stream-cache`, `--moe-stream-io-threads`, `--moe-stream-direct`). The PR is unmerged and not in llama-cpp-python.

The target is a ~1T-A40B model at Q4, about 600 GB, on the 4 TB drive. A second question is whether splitting the reads across both drives (RAID0) speeds the stream.

Plan:
1. Drive read ceilings (this file).
2. The PR branch built standalone: `llama-bench` / `llama-server`, layer split over the two 3090s, explicit cache size, `--moe-stream-io-threads` tuned first.
3. Only if step 2 is interesting: a throwaway LLMVP branch, not a port.

## Step 1: drive read ceilings (`diskbench.py`, 2026-10-14)

`diskbench.py` models the PR's I/O pool, since fio is not installed:
- N threads each issue O_DIRECT `pread`s at random 4 KiB-aligned offsets.
- The test file is 32 GiB of written random data per drive. Trimmed blocks would read back without touching NAND.
- Every cell ran for 5 s.
- Raw rows are in `results/diskbench_20261014_124808.json`.

Drives: two WD SN850X, both PCIe 4.0 x4.
- `nvme0`: 4 TB data drive, on CPU lanes (root port 00:06.0).
- `nvme1`: 2 TB boot drive, behind the chipset (root port 00:1a.0, DMI 4.0 x8).

Read GB/s by block size and thread count, per drive (the two drives agree within 1 %):

| block | 1 thread | 2 | 4 | 8 | 16–32 |
|---|---|---|---|---|---|
| 256 KiB | 2.2 | 3.4–3.7 | 5.9–6.1 | 6.9 | 6.9 |
| 1 MiB | 4.4–4.6 | 6.7–6.8 | 6.9 | 6.9 | 6.9 |
| 4 MiB | 6.1 | 6.8–6.9 | 6.9 | 6.9 | 6.9 |
| 16–32 MiB | 6.7–6.8 | 6.9 | 6.9 | 6.9 | 6.9 |

Both drives read at once: **13.6–13.8 GB/s** (6.8–6.9 + 6.8–6.9) at every block size and every thread count tested. Neither the chipset link nor the CPU limits the pair; two drives read twice as fast as one.

What this means:
- **One drive is a flat 6.9 GB/s ceiling for expert slabs.** A Q4 expert of a ~1T MoE is about 8–25 MB. Reads that size saturate a drive with 2 threads. 256 KiB pieces need 8.
- **Striping across both drives doubles it to ~13.8 GB/s,** with no shared-link penalty. For the PR this needs block-level striping (md RAID0). A split GGUF on two drives does not help, because layers are read in order and only one drive would be busy at a time.
- **Rough per-token cost** (an estimate, to check in step 2). Take ~25B routed parameters active per token at Q4, about 14 GB of expert weights per token. With a cache hit rate h, the I/O floor is:
  - one drive: ~2(1−h) s per token;
  - striped: ~(1−h) s per token.
  
  At h = 0.75 (the PR author's GLM-5.2 runs) that is a ~2 vs ~4 tokens/s ceiling from I/O alone, before compute.
- **Space for RAID0.** md RAID0 accepts members of unequal size, but only the common size is striped. A ~600 GB model striped needs ~300 GB on each drive. The boot drive has ~128 GB free in `/home`. A 1 TB partition (`nvme1n1p3`) is not mounted in Linux and looks like a Windows install; using it is the operator's decision.

The two 32 GiB test files were removed afterwards (operator, 2026-10-14). `diskbench.py prepare` recreates them in ~6 s per drive.

## Step 2a: PR #25294 on this machine, validated with OLMoE (2026-10-14)

Setup:
- **Build:** `~/build/moe_stream/llama.cpp` at the PR head (1248fd8, merged with master 2026-07-05). CUDA, sm_86. It is separate from the llama-cpp-python vendored tree.
- **Model:** OLMoE-1B-7B Q4_K_M (64 experts, 8 used per token), the PR author's own validation model.
- **Run:** `llama-server -ngl 99 -sm layer` across both 3090s. A 512-token prompt, then 128 greedy tokens.
- **Code and data:** `validate_olmoe.py`; per-arm server logs and `summary.json` in `results/olmoe_20261014_130713/`.

| arm | prompt t/s | gen t/s | same text as baseline |
|---|---|---|---|
| baseline (no streaming) | 17,053 | 517 | — |
| stream, 24 slots, 4 I/O threads | 1,239 | 60.1 | yes |
| stream, 32 slots, 4 I/O threads | 1,444 | 80.3 | **no** (diverges at char 378 of 551) |
| stream, 64 slots (= every expert) | 16,962 | 519.5 | yes |
| stream, 24 slots, 1 I/O thread | 807 | 44.1 | yes |
| stream, 24 slots, 8 I/O threads | 1,192 | 59.9 | yes |
| stream, 24 slots, `--moe-stream-direct` | 836 | 34.2 | yes |
| stream, 24 slots, plus `--cpu-moe` | 1,238 | 60.3 | yes, and identical to 24 slots |

The 4 GB file sat in the page cache, so these rows measure the cost of the streaming machinery, not the disk.

Findings:
- **It works on CUDA with layer split over two GPUs.** With every expert cached it runs at full speed.
- **It is not bit-exact in every configuration.** The 32-slot arm diverged; the PR thread reports the same on long generations.
- **I/O threads:** 1 → 4 is worth +36 % in generation; 8 adds nothing.
- **O_DIRECT is slower than buffered reads** (34 vs 60 tok/s). Buffered reads let RAM act as a second cache tier, which agrees with the thread.
- **The expert cache always lives on the GPU.** `--cpu-moe` is overridden, so a cache in RAM is not an option in this PR.
- **The slot minimum depends on the batch** (`llama-graph.cpp`). A ubatch touching more experts than the cache holds runs in waves, and waves need at least 3 × n_expert_used slots. With `-ub 1` (one token per pass) n_expert_used slots suffice, but then prompts are also processed one token at a time.

### What that means for MiMo-V2.6-Pro (ggml-org MXFP4 GGUF, 554 GB)

Shapes come from the conversion log: 70 layers (1 dense + 69 MoE), hidden size 6144, 384 experts with top-8, expert FFN 2048, 128 q heads / 8 kv heads.

Weights:
- **Non-expert tensors are all BF16.** That is ~21.1B parameters, about 42 GB: attention 18.7B, embeddings 1.9B, dense layer 0.3B.
- **One expert slot is ~20 MB** (3 × 6144 × 2048 at MXFP4).

Expert cache at each slot count (slots per layer × 69 layers):

| slots per layer | cache |
|---|---|
| 8 (`-ub 1` only) | ~11 GB |
| 12 | ~17 GB |
| 24 (batched prompts) | ~33 GB |

VRAM against the 48 GB of the two 3090s:
- **As published (BF16 non-experts):** does not fit at any slot count. 42 GB + ≥ 11 GB is over 48 GB.
- **Non-experts requantized to Q8_0 (~22 GB):** fits with `-ub 1` and 8–12 slots. Generation and prompt processing would both be roughly ~1 token/s (an estimate).
- **Non-experts at Q4_K (~11 GB):** 24 slots and batched prompts come to about 48 GB. Too tight.

### Step 2b: the PR merged onto current master (2026-10-14)

Why: the PR's July base predates the `mimo2` fixes MiMo-V2.6-Pro needs. Since then upstream has
- fixed the mimo2 SWA pattern load (#28865);
- fixed tensor split for fused QKV with uneven K/V head sizes (#29294);
- added MiMo MTP and DFlash support.

What the merge took:
- Branch `moe-stream-on-master` in `~/build/moe_stream/llama.cpp`, with origin/master merged into the PR.
- 26 conflict hunks in 10 files, resolved by `~/build/moe_stream/resolve_merge.py`. Every hunk keeps both sides.
- Upstream's `load_mode` replaces the PR's `use_mmap` switch.
- `TENSOR_STREAMED` moves to bit 6, because upstream's ALLOW_RESHAPE and READ_LAZY took bits 4 and 5.
- `build_lora_mm_id` takes both the PR's `ids_scale` and upstream's MoE-cache `slots`.
- Streamed-expert routing applies to real model layers only, not head blocks.
- The PR's uses of `hparams.n_expert_used` become `n_expert_used_max()`, now that upstream's per-layer method replaced the field.

It builds with CUDA. Output check against an unmerged PR-head build, CPU only (`-ngl 0`, 8 threads, beside the live mission):

| build | stream, 24 slots | stream, 64 slots (every expert) |
|---|---|---|
| unmerged PR head | diverges at char 333 of 561 | exact |
| merged | diverges at char 280 of 539 | exact |

The divergence comes from the PR, not the merge. With every expert cached the output is exact. When a ubatch runs in waves, the wave outputs are summed in a different order, so a greedy generation eventually flips a token: 32 slots on CUDA and 24 slots on CPU. The two builds' baselines also differ from each other, because three months of kernel changes separate them.

Results are in `results/olmoe_20261014_134141_merged_cpu/` and `results/olmoe_20261014_134357_prbase_cpu/`.

### Correction (2026-10-14 16:10 MDT): the published MXFP4 GGUF is already option (a)

The "non-experts are BF16" reading above was wrong. It came from the convert.log of ggml-org's intermediate BF16 conversion, not the file we downloaded. Reading the tensors of the downloaded `MiMo-V2.6-Pro-RL-MXFP4-*` parts directly:

| tensors | type | size |
|---|---|---|
| routed experts | MXFP4 | 531.35 GB |
| `attn_qkv` | Q8_0 | 12.40 GB |
| `attn_output` | Q8_0 | 7.49 GB |
| `output` and `token_embd` | Q8_0 | 1.0 GB each |
| router | F32 | 0.65 GB |
| dense layer 0 | Q8_0 | 0.33 GB |

- **Non-expert total:** 22.85 GB.
- **One expert slot:** 20.04 MB (531.35 GB / (69 × 384)).

A `MXFP4_MOE` dry run reported quant size equal to model size, which confirms nothing would change. The re-quantization was stopped. It had already written a byte-identical partial copy in `mimo-v2.6-pro-rl-q8ne/`.

Revised VRAM budget for the two 3090s (48 GB): ~22 GB of non-expert weights (token_embd may stay on the CPU), plus slots × 69 × 20 MB, plus KV and compute buffers.

| slots per layer | cache | total |
|---|---|---|
| 8 | 11.1 GB | ~35 GB |
| 12 | 16.6 GB | ~41 GB |
| 16 | 22.1 GB | ~47 GB (borderline) |
| 24 (batched prompts) | 33.2 GB | ~57 GB, does not fit |

So `-ub 1` stays.

## Step 3: MiMo-V2.6-Pro-RL streamed from one drive (2026-10-14 16:10–16:33 MDT)

Model and setup:
- ggml-org MXFP4 GGUF as published: 554 GB on the 4 TB SN850X, 1.02T total, 42B active, 384 experts top-8.
- Merged PR build (`moe-stream-on-master`).
- `llama-server -ngl 99 -sm layer -ts 1,1 -c 8192 -fa on -ub 1 --moe-stream-io-threads 4`, buffered reads.
- One chat prompt (89 tokens), 256 greedy tokens.
- Results in `mimo_20261014_161025/` (`summary.json`, server logs).

| slots per layer | load | prompt tok/s | generation tok/s | VRAM per GPU (MiB) |
|---|---|---|---|---|
| 8 | 10 s | 0.78 | 0.76 | 16,312 / 16,686 |
| 12 | 15 s | 0.78 | 0.80 | 18,990 / 19,288 |
| 16 | 10 s | 0.85 | 0.84 | 21,666 / 21,887 |

Findings:
- **A 1T MoE runs on this machine:** ~0.8 tokens/s for both prompt and generation, on one drive. The estimate was ~1.
- **It loads in 10–15 s.** Only the 22 GB of non-expert weights load up front; experts stream in on demand.
- **Cache size barely matters.** Going from 8 to 16 slots per layer gains about 10 %. Even 16 slots is 4 % of a layer's 384 experts, so hits come only from token-to-token reuse.
- **16 slots fit**, with ~2 GB to spare on each 3090.
- **Every token needs about 8 × 69 × 20 MB ≈ 11 GB of experts.** At 0.8 tok/s with no cache hits that would be ~8.8 GB/s, more than one drive's 6.9 GB/s. So the page cache (RAM) and the GPU slots must be serving part of it.
- **Whether the drive is the limit was not measured.** The PR's hit-rate stats did not print at the default log level, and disk reads were not counted. That is the next measurement, and it decides whether RAID0 is worth it.
- **Answer quality:** with temperature 0, the 256 tokens were all reasoning, and correct: ν1 1086 (A1g), ν4 712 (Eg), 282/155 lattice modes (Eg), ν2 IR-only near 875. The model had not reached its final answer.

Not pursued with `-ub 1`: speculative decoding with the shipped DFlash/MTP drafters. It verifies several tokens per pass, which needs batches, which needs at least 24 slots per layer (~33 GB), and that does not fit.

## Step 4: where the time goes (2026-10-14 17:00–17:25 MDT)

`measure_mimo.py`, 16 slots, 4 I/O threads, 1,023 generated tokens. Full table and reading in `MIMO_1T_STREAMING.md`. Results in `mimo_measure_20261014_170009/`.

| measure | value |
|---|---|
| load stall | 96 % of wall time; 18.5 ms per layer per token |
| slot hit rate | 36.4 % |
| expert bytes uploaded | 7.84 TB, ~7 GB per token: 62 % from the drive, 38 % from the page cache |
| drive | median 3.36 GB/s against a 6.9 GB/s ceiling; never saturated |
| host-to-GPU | 6.2 GB/s mean; bursts to 12.5 GB/s per card |

- The run is latency-bound per layer (router → loads → upload → compute), not drive-bandwidth-bound.
- RAID0 is projected at about +30 %. More I/O threads is the free experiment.
- The hard ceiling is ~1.5–1.7 tok/s, set by PCIe x8 uploads.
- Still reasoning at 1,023 tokens: a full answer is more than 20 minutes.

## Step 5: I/O-thread sweep (2026-10-14 18:33–18:55 MDT)

`measure_mimo.py`, 16 slots, `-ub 1`, 256 generated tokens, all in one GPU window. LLMVP first had to finish a 16k-token vision stream before it could exit, so the window opened late.

All three runs had **identical routing**: 120,473 misses each, hit rate 36.32 %. Greedy decoding with the same prompt makes the same expert choices, so the I/O thread count is the only variable.

| I/O threads | prompt tok/s | gen tok/s | stall per layer per token | drive mean / peak (GB/s) |
|---|---|---|---|---|
| 4 | 0.79 | 0.77 | 18.15 ms | 3.28 / 5.16 |
| 8 | 0.84 | 0.82 | 17.01 ms | 3.49 / 5.33 |
| 16 | 0.83 | 0.81 | 17.19 ms | 3.45 / 5.19 |

- **8 threads is worth +6 %; 16 adds nothing.** Use 8. The drive's queue depth was not the limit.
- **Per miss, the cost adds up serially.** 17 ms over 5.09 misses per layer-token is ~3.3 ms per 20 MB expert. That is almost exactly the drive share (~12.4 MB at 6.9 GB/s ≈ 1.8 ms) plus the upload (20 MB at ~12.5 GB/s ≈ 1.6 ms). Reads and uploads are effectively serialized per expert.
- **The likely mechanism:** each I/O thread `pread`s, then calls `ggml_backend_tensor_set`. On CUDA that is a synchronous copy to the layer's ONE device, so the threads queue on it.
- **This also explains why 16 threads does not help.** More readers only queue at the same device copy.
- **Implication for tensor split:** each card would take half of every expert, so two copy queues run at once. That halves the upload term, and the projection is ~3.3 → ~2.5 ms per miss, about 1.0 tok/s.
