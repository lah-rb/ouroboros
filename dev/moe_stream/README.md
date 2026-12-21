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
| 64 slots (= every expert; the PR switches streaming off) | 16,962 | 519.5 | yes, but not a streaming run |
| stream, 24 slots, 1 I/O thread | 807 | 44.1 | yes |
| stream, 24 slots, 8 I/O threads | 1,192 | 59.9 | yes |
| stream, 24 slots, `--moe-stream-direct` | 836 | 34.2 | yes |
| stream, 24 slots, plus `--cpu-moe` | 1,238 | 60.3 | yes, and identical to 24 slots |

The 4 GB file sat in the page cache, so these rows measure the cost of the streaming machinery, not the disk.

Findings:
- **It works on CUDA with layer split over two GPUs.** At 24 slots the output matched the baseline exactly in every I/O configuration, with misses.
- **A 64-slot cache is not a streaming run.** When the slots cover every expert the PR logs "streaming disabled, loading normally", so that row's full speed and exact text say nothing about streaming (corrected 2026-10-14 evening; it was first read as "exact with every expert cached").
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

| build | stream, 24 slots | 64 slots (streaming off, a control) |
|---|---|---|
| unmerged PR head | diverges at char 333 of 561 | exact |
| merged | diverges at char 280 of 539 | exact |

The divergence comes from the PR, not the merge. The 64-slot column is a control, not a streamed run: the PR switches streaming off when the slots cover every expert. When a ubatch runs in waves, the wave outputs are summed in a different order, so a greedy generation eventually flips a token: 32 slots on CUDA and 24 slots on CPU. The two builds' baselines also differ from each other, because three months of kernel changes separate them.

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
- **Correction (step 6):** tensor split gave each layer two copy queues and changed nothing, so threads queueing on one device copy is NOT the mechanism. Step 7 finds the real one.

## Step 6: tensor split (2026-10-14 19:05–19:30 MDT)

The question: with `-sm tensor`, each card holds half of every expert, so a miss uploads over both PCIe links at once. Does that shorten the stall?

Making it load:
- **OLMoE cannot be the gate model.** Upstream refuses it: "LLAMA_SPLIT_MODE_TENSOR not implemented for architecture 'olmoe'" (`results/olmoe_20261014_190503_tensor/`). gpt-oss-20b MXFP4 (32 experts, top-4, 12 GB) stands in. mimo2 and gpt-oss are both allowed.
- **The PR's streaming aborted under tensor split** at `GGML_ASSERT(tensor_axis_0 != nullptr)` in `llama_meta_device_get_split_state` (`results/olmoe_20261014_191213_tensor_gptoss/`). That function assigns each weight's split by name, and two names broke it:
  - gpt-oss's resident expert biases take their split from `ffn_down_exps.weight`. When streamed, that weight is not a model tensor, so the lookup returned nullptr.
  - The cache tensors are named `<weight>.stream_cache`. No rule matches that name, so they would have fallen through to MIRRORED: a full copy of every slot on both cards, and every miss uploaded twice.
- **`patch_tensor_split.py`** fixes both, in two hunks in `src/llama-model.cpp`:
  - a cache tensor splits like the weight it caches (up/gate on axis 1, down on axis 0);
  - the reference lookup falls back to the layer's cache tensor.
  
  The meta buffer's `set_tensor` already accepts the slot-sized partial writes the I/O threads make. The cache logs as `Meta() expert cache size = 10557.00 MiB (16 slots per layer)`, which is half of 16 × 69 × 20 MB per card, so it is split, not mirrored.

gpt-oss-20b gate under `-sm tensor` (`results/olmoe_20261014_192042_tensor_gptoss/`):

| arm | prompt t/s | gen t/s | same text as its baseline |
|---|---|---|---|
| baseline | 5,219 | 245.3 | — |
| baseline, `-ub 1` | 311.2 | 247.4 | — |
| 32 slots (every expert; streaming off, a control) | 5,272 | 252.2 | yes |
| stream, 8 slots, `-ub 1` | 24.6 | 17.2 | **yes**, 502/502 chars against the `-ub 1` baseline |

Streaming with real misses is exact under tensor split.

MiMo-V2.6-Pro under `-sm tensor`: 16 slots, 8 I/O threads, `-ub 1`, 256 tokens (`results/mimo_measure_20261014_192219/`), against step 5's layer-split run with the same settings:

| | layer split | tensor split |
|---|---|---|
| prompt / gen tok/s | 0.84 / 0.82 | 0.80 / 0.82 |
| stall per layer per token | 17.01 ms | 17.34 ms |
| misses (hit rate) | 120,473 (36.32 %) | 119,977 (36.58 %) |
| GPU receive, median while busy | 6.2 and 6.5 GB/s, the cards taking turns | 3.1 and 3.0 GB/s, both at once |
| process file reads (drive + page cache), median | — | 5.5 GB/s (drive 3.6) |

- **Tensor split works and is exact, but it is no faster.** Each link carries half as much, yet the combined rate into the GPUs stayed at ~6 GB/s, and that is the rate the process reads its files at. The limit is on the host read side, upstream of PCIe.
- The answer is coherent, strong mineralogy. It matches the layer-split text for ~45 tokens and then words things differently, which is expected when the float summation order changes.

## Step 7: the host read path (2026-10-14 19:31 MDT, `readpath_bench.py`)

The PR's I/O worker (`llama_moe_stream::worker_loop`) runs one job per miss. For each of the expert's three weights (gate, up and down, ~6.7 MB each at separate file offsets), the job does a buffered `pread` into pageable staging and then a synchronous `ggml_backend_tensor_set`, strictly one after another. A layer's ~5 misses run in parallel on separate threads, and the layer waits for the slowest.

The bench times one layer's misses: 5 × 20 MB from the MiMo GGUF, evicted from the page cache first (`posix_fadvise DONTNEED`), so every byte comes from the drive. It ran 30 trials with the arms interleaved, CPU only, beside the live mission (`results/readpath_20261014_193136.json`; `..._193117.json` is a 3-trial smoke run).

| one layer's misses, read as | median | rate |
|---|---|---|
| buffered, one read per expert (the PR's pattern) | 21.9 ms | 4.8 GB/s |
| buffered, 4 chunks per expert on parallel threads | 16.6 ms | 6.3 GB/s |
| buffered, 16 chunks per expert | 16.8 ms | 6.3 GB/s |
| buffered, after `WILLNEED` on all misses | 21.5 ms | 4.9 GB/s |
| O_DIRECT, one read per expert (`--moe-stream-direct`) | 16.1 ms | 6.5 GB/s |
| O_DIRECT, 4 chunks | 16.1 ms | 6.5 GB/s |

`read_ahead_kb` on the model drive is 128.

What it means. In the tensor-split run each layer-token read 64.8 MB from the drive (1,533 GB over 23,648 remap calls) and 37.8 MB from the page cache.
- **The drive read is the largest term.** At the PR's 4.8 GB/s, the drive part alone is ~13.5 ms of the 17.3 ms stall. The rest is the uploads and the remap.
- **Why the drive averaged half its ceiling:** it idles while the router runs and while RAM-served misses and uploads finish. Step 4's "the drive is not the bottleneck on its own" was wrong. The drive is the bottleneck, read through a narrow pattern.

Levers, in order of cost (projections, not measured):
1. **Chunked reads in the worker:** split each weight's read across the I/O threads, keeping buffered reads so the page-cache tier stays. The bench reads the same misses 30 % faster (6.3 vs 4.8 GB/s). Projected: the drive term drops 13.5 → 10.3 ms, the stall ~14 ms, ~1.0 tok/s. This is a small change in `worker_loop`.
2. **Overlap reads with uploads within a miss:** double-buffered, pinned staging. This hides part of the remaining ~3.8 ms.
3. **RAID0 over both drives:** once reads are chunked, the drive term is the limit, and striping halves it. With 1 and 2, roughly 1.5–2 tok/s.

Two things that do not help:
- **O_DIRECT alone.** It reaches 6.5 GB/s, but it bypasses the page cache, which serves 38 % of misses, so all ~103 MB per layer come from the drive (~16 ms).
- **`WILLNEED` hints.** No faster than the plain reads.

Revised ceiling: about 7 GB per token must cross PCIe 4.0 x8.
- Under layer split the cards take turns at ~12 GB/s: ~1.7 tok/s.
- Under tensor split both links carry it at once, ~24 GB/s: ~3 tok/s, unless the hit rate rises.

So tensor split raises the hardware ceiling. It is just not the binding constraint yet.

## Step 8: chunked parallel reads (2026-10-14 19:40–20:12 MDT, `patch_chunked_reads.py`)

The change, in the throwaway build only:
- With `LLAMA_MOE_STREAM_READ_CHUNK_KB > 0`, a load's job splits every weight of its expert into chunks and hands them to a separate reader pool (`LLAMA_MOE_STREAM_READ_THREADS`, default 32).
- Reads stay buffered, so the page cache is still the RAM tier.
- When all the chunks are in, the job uploads each weight with one `tensor_set`, as before. Uploads must stay whole-weight: under tensor split the meta buffer takes partial writes only in whole slots on axis 1.
- Unset or 0 keeps the PR's path byte for byte. O_DIRECT also keeps the PR's path.
- Both paths now count read and upload time per load. The counts print at exit at `-lv 4` as `moe stream: io per load`, and `measure_mimo.py` records them as `stream_io`.

**CPU check first,** with the GPUs hidden (`CUDA_VISIBLE_DEVICES=""`), on OLMoE at 24 slots:
- The original and chunked paths produce byte-identical text (`results/olmoe_20261014_194731_cpu_origread/`, `..._194824_cpu_chunkread/`).
- At `-lv 4` both paths have the same 1,659 misses.

**GPU window, 16 slots, 8 I/O threads, `-ub 1`, 256 tokens.** The three runs were back to back in one window (`results/mimo_measure_20261014_195128/`, `_195817/`, `_200546/`):

| run | prompt / gen tok/s | stall per layer-token | per load: read / upload | drive mean while busy | GPU receive, median |
|---|---|---|---|---|---|
| layer split, PR's reads (control) | 0.78 / 0.78 | 18.02 ms | 12.37 / 3.24 ms | 3.59 GB/s | 6.0 + 5.9 GB/s, taking turns |
| layer split, 2 MiB chunks | 0.86 / 0.85 | 16.38 ms | 9.50 / 5.03 ms | 3.92 GB/s | 6.8 + 6.9 GB/s, taking turns |
| tensor split, 2 MiB chunks | 0.96 / **0.98** | 14.44 ms | 9.18 / 3.97 ms | 4.16 GB/s | 4.0 + 3.9 GB/s, at once |

- **Exact:** the chunked layer-split text equals the control's and step 5's, all 1,457 chars. The routing is identical too, 120,473 misses in each.
- **Fair comparison:** each run read 1.52–1.61 TB from the drive, so page-cache warm-up between runs did not skew it. The control ran at 0.78 against step 5's 0.82 with the same settings, so compare within a window: there is about 5 % variance between windows.

Findings:
- **Chunking makes the reads 23 % faster** (12.4 → 9.5 ms per load). That is in line with the bench's +30 %.
- **Under layer split, the uploads got slower** (3.2 → 5.0 ms). A layer's misses now finish reading together and queue on the one card's copy. The net gain is +9 %.
- **Tensor split absorbs that queue.** Each miss uploads half to each card, so the upload is 4.0 ms. Together that is **+26 % over the control: 0.98 tok/s**, which is the step-7 projection.
- **Neither lever pays alone.** Tensor split by itself gained nothing (step 6), because reads dominated. Chunking by itself moves the queue to the upload.

**Where a load's time goes now** (tensor split, chunked): read 9.2 + upload 4.0 ≈ 13.2 ms of the 14.4 ms stall. The two still run back to back.

Next levers (projections, not measured):
1. **Overlap the uploads with the reads.** Upload each weight as soon as its own chunks land, instead of after all three, and stage in pinned memory so the upload itself is faster. This hides most of the 4 ms: ~10–11 ms, **~1.3 tok/s**.
2. **RAID0 over both drives:** halves the drive part of the read.
3. With both: roughly **1.6–2 tok/s**. That is still under tensor split's PCIe ceiling of ~3 tok/s.

## Step 9: upload overlap and pinned staging (2026-10-14 20:15–20:54 MDT, `patch_upload_overlap.py`)

This applies on top of the chunked-read patch, as two independent switches:
- **`LLAMA_MOE_STREAM_OVERLAP=1`:** a load still queues every chunk at once, but each weight uploads as soon as its own chunks land, while the readers continue with the next weights.
- **`LLAMA_MOE_STREAM_PINNED=1`:** each worker's staging buffer comes from the first GPU's pinned host buffer type (`CUDA_Host`, i.e. `cudaMallocHost`; portable across both cards under UVA). An upload is then a direct DMA, with no bounce through the driver.

The per-load line now reads: read = time spent waiting on reads, upload = time spent in `tensor_set`, total = from submit to the last upload.

**CPU check** (OLMoE, 24 slots, GPUs hidden): with overlap on, the text is identical to the original read path and the misses are the same 1,659 (`results/olmoe_20261014_202741_cpu_overlap/`). Without a GPU, the pinned switch falls back to pageable memory and logs it.

**GPU window:** four runs, all tensor split, 2 MiB chunks, 16 slots, 8 I/O threads, `-ub 1`, 256 tokens (`results/mimo_measure_20261014_203035/`, `_203641/`, `_204241/`, `_204816/`):

| run | prompt / gen tok/s | stall per layer-token | per load: read / upload / total | process reads, median | GPU receive, median |
|---|---|---|---|---|---|
| chunked (step 8; the control) | 0.96 / 0.98 | 14.44 ms | 9.16 / 3.97 / 13.15 ms | 6.6 GB/s | 3.8 + 3.8 GB/s |
| + overlap | 0.98 / 1.00 | 14.14 ms | 8.68 / 4.10 / 12.79 ms | 6.8 GB/s | 4.0 + 4.0 GB/s |
| + pinned | 1.05 / 1.08 | 13.10 ms | 8.95 / 2.52 / 11.49 ms | 7.2 GB/s | 4.2 + 4.2 GB/s |
| + both | 1.07 / **1.10** | 12.80 ms | 8.59 / 2.54 / 11.15 ms | 7.4 GB/s | 4.2 + 4.2 GB/s |

- **Exact:** all four texts equal step 8's. Every run had the same 119,977 misses and read 1,521–1,523 GB from the drive.
- **The control reproduced step 8** to within 0.01 ms of stall, so this window compares directly with the last one.

Findings:
- **Pinned staging is the real gain:** uploads drop from 4.0 to 2.5 ms per load, and generation rises +10 %.
- **Overlap adds only +2 %.**
  - It can hide only the earlier weights' uploads, behind the later weights' reads.
  - The last weight's upload still sits on the critical path.
  - The reads themselves are the drive, which all of a layer's loads share. Finishing one weight early does not make the drive faster.
- **Combined: 1.10 tok/s.** That is +12 % over step 8 and **+41 % over the PR as published** (0.78 in step 8's same-window control). It falls short of the ~1.3 projected, because overlap hid little.

**Where the time goes now:** each layer-token reads 64.3 MB from the drive inside a 12.8 ms stall, about 5.0 GB/s.
- Chunked buffered reads top out near 6.3 GB/s (step 7), so the drive alone needs ~10.2 ms per layer-token at this hit rate.
- **We are at ~80 % of one drive's floor.** The drive is now the binding constraint.
- The remaining ~2.6 ms is the last upload, the remap, and the gap before each layer's reads start.

Levers left (none measured yet):
- **A second drive.** For RAID0, a 554 GB model needs about 280 GB on each drive, but the boot drive has 125 GB free on `/home` (2026-10-14).
  - **A cheaper variant:** a custom GGUF split that puts every layer's `ffn_down_exps` (a third of the expert bytes, ~177 GB) on the boot drive. Each load then reads from both drives at once. A partial version (down tensors of the layers that fit) is possible today.
  - A third NVMe would do it outright.
- **A higher hit rate.** Either VRAM (more slots), or a REAP-pruned Pro: fewer experts, so a larger fraction fits in the cache.
- **Prefetch from a predicted next-layer route.** The ceiling is small: the drive is already busy ~80 % of the stall.

## Step 10: two drives without RAID, every layer's `ffn_down_exps` on the boot drive (2026-10-14 21:20–21:57 MDT)

RAID0 needs ~280 GB on each drive. The boot drive had 125 GB free; moving `~/tmp/zero3_smoke` to `/mnt/rockolmo/scratch/` (operator, 2026-10-14) raised that to 480 GB. A model does not need block-level striping to read from two drives: a load reads its expert's gate, up and down slabs at once (step 8), so the three only need to live on different drives.

**`resplit_by_tensor.py`** writes a new split set of the GGUF. The source is never modified.
- The parts keep the source's grouping, minus the moved tensors.
- One last part holds every tensor matching `--pattern` (default `ffn_down_exps`). It is written to `--moved-dir` and symlinked into `--out-dir`, so the loader sees an ordinary `-0000i-of-0000N` set.
- Metadata KVs are copied byte for byte; only `split.no`/`split.count` change.
- Data is copied in-kernel (`sendfile`) and evicted as it goes, so the copy does not flush the live mission's page cache.
- `--verify` compares names, types, shapes, sizes and 3 × 1 MiB samples per tensor against the source.

For MiMo the set is 8 parts, written in 5.6 min:
- `~/models/moe_stream/mimo-v2.6-pro-rl-splitdown/`: 377 GB on the 4 TB drive.
- `~/moe_stream_bootdrive/mimo/`: the 177 GB part 8, on the boot drive.

Both were deleted on 2026-12-21, on the operator's word. No config used the set by then: the rig serves MiMo from its 7-part copy on the RAID0 stripe (`/mnt/stream`). `resplit_by_tensor.py` can write the set again from that copy.

The check was all 691 tensors, VERIFY PASS. Before that, OLMoE was re-split the same way. It loads, and on CPU it gives text byte-identical to the single file, with and without streaming (`results/olmoe_20261014_213119_cpu_splitdown/`).

**GPU window:** all arms tensor split, 2 MiB chunks, overlap, pinned, 16 slots, 8 I/O threads, `-ub 1`, 256 tokens (`results/mimo_measure_20261014_214107/`, `_214650/`, `_215135/`):

| run | prompt / gen tok/s | stall per layer-token | per load: read / upload / total | read from 4 TB / boot drive | drives' mean while busy |
|---|---|---|---|---|---|
| original set (the control) | 1.04 / 1.04 | 13.46 ms | 9.18 / 2.48 / 11.68 ms | 1,632 / 0 GB | 4.77 GB/s / — |
| split set, 32 readers | 1.28 / **1.28** | 10.91 ms | 7.06 / 2.63 / 9.70 ms | 1,133 / 554 GB | 3.99 / 2.05 GB/s |
| split set, 64 readers | 1.22 / 1.22 | 11.41 ms | 7.51 / 3.16 / 10.72 ms | 1,125 / 551 GB | 3.80 / 1.95 GB/s |

- **Exact:** all three texts equal step 8's. Every run had the same 119,977 misses.
- **Both drives work at once.** In the split runs both read in 270 of 284 seconds sampled. The bytes divide 2:1, as placed.
- **+23 % over the same-window control:** 1.04 → 1.28 tok/s, with the stall 13.5 → 10.9 ms.
- **The control ran slower than step 9's 1.10.** The re-split read the whole original set with `DONTNEED`, which evicted it from the page cache, so this window read ~1.65 TB from disk against step 9's 1.52. The split set started just as cold for its own files, so the comparison is fair. Warm, both would be somewhat faster.
- **64 readers is worse than 32:** deeper queues add contention, not throughput.

**Where it stands:** the 4 TB drive still carries 2/3 of each layer's bytes, 47.9 MB per layer-token, at ~4.4 GB/s inside the stall. It remains the bottleneck.
- With three equal tensors per expert, 2/3 is the best any placement can do, because a tensor cannot span files.
- RAID0 splits every read in half: projected ~8.5 ms, **~1.6 tok/s** (not measured). It needs equal partitions of ~280–300 GB on both drives: one from the Windows shrink, one from shrinking the rockolmo ext4.

## Step 11: the stripe (2026-11-28)

The operator's ask (2026-11-28): run MiMo-V2.6-Pro from the striped partitions and compare with the earlier runs from the plain partition. Step 10 projected ~8.5 ms of stall and ~1.6 tok/s for a true 50/50 split; this measures it.

**The stripe** (built 2026-11-13, empty until today): `/mnt/stream` is an md RAID0 with 512 KiB chunks over two equal partitions of 1,024,000,000 sectors, ext4, 960 GiB.
- One member is the 2 TB boot drive's partition 5 (root port 00:1a.0, chipset). The other is partition 1 of the second 4 TB SN850X, installed 2026-11-13 (root port 00:1b.0, also chipset). Both sit behind the DMI 4.0 x8 uplink; rockolmo is alone on CPU lanes (00:06.0).
- `fio` on the day it was built: 13.8 GB/s read through the stripe, 6.9 GB/s through one drive.
- The kernel reads ahead 2,048 KiB on the md device and 128 KiB on each plain drive. That is how the volumes are configured; changing it needs root. Every request is still cut to 128 KiB (`max_sectors_kb`) on all four devices.
- **The kernel's drive names have moved since October** (rockolmo is `nvme0n1`, the new drive `nvme1n1`, the boot drive `nvme2n1`). `measure_mimo.py` now finds the drives by serial and reports them by role: `rockolmo`, `boot`, `new`.

**The weights on the stripe:** the original seven parts (554 GB) copied to `/mnt/stream/mimo-v2.6-pro-rl/` by `~/tmp/moe_stripe/copy_to_stripe.sh`: seven `cp`s at once, 128 s (4.3 GB/s), then `cmp` of every part against its source. The source is only read. RAID0 has no redundancy and one member is on the system drive, so the stripe holds only this copy.

**The window** (`stripe_window.py`): three arms, each step 10's best configuration — tensor split, 2 MiB chunked reads on 32 readers, upload overlap, pinned staging, 16 slots, 8 I/O threads, `-ub 1`, 256 greedy tokens of the same prompt.

| arm | the weights | steps 9–10 measured |
|---|---|---|
| A, one drive | the original set on rockolmo | 1.10 tok/s warm (step 9), 1.04 cold (step 10) |
| B, two drives, split by tensor | the re-split set: every `ffn_down_exps` on the boot drive, the rest on rockolmo | 1.28 tok/s (step 10) |
| C, the stripe | the original set on `/mnt/stream` | — |

- Order A B C C B A, in one window: windows differ by ~5 % (step 8), and the two runs of an arm give the window's own spread.
- **Every arm starts cold.** `measure_mimo.py --cold` evicts all three sets from the page cache before each run, and records how much of the arm's set the cache still holds (`fincore`). In October the arms started with whatever the previous run had left.
- No mission and no LLMVP are running, so there is nothing to pause or restore.

**Registered before any run:**
- **S1, exact.** C's text equals A's, and both equal October's tensor-split text (622 characters); every run has the same 119,977 misses. If not, the speeds are not comparable until the difference is explained.
- **S2, the speed** (generation tok/s, the mean of an arm's two runs; the spread is the largest gap between an arm's two runs):
  - **AS PROJECTED** if the stripe is at 1.50 tok/s or more;
  - **IN PART** if it is under 1.50 and beats the split by more than the spread;
  - **LEVEL WITH THE SPLIT** if it is within the spread of the split;
  - **BELOW THE SPLIT** otherwise.
- **S3, both members at once.** The two members are both reading in at least 90 % of the seconds either reads, and the bytes divide 45–55 % each.
- **S4, where the time goes.** The read wait per load against A's (step 10: 9.18 ms one drive, 7.06 ms split). Halved would be ~4.6 ms.

**What I expect:** 1.40–1.55 tok/s. A's stall of ~13.5 ms is ~9.2 ms of read wait plus ~4.3 ms that a second drive does not touch (the upload, the remap, the gap before a layer's reads start). Halving the read gives ~8.9 ms and ~1.55 tok/s; if md and the shared chipset uplink leave the read at ~5.5 ms, ~1.4. Either way the part the drives do not touch becomes about half of the stall, so a third drive would buy less than this one does.

### Step 11, the follow-up window: registered 2026-11-28 15:08, before it ran

The registered window (result below) put the stripe under the split, and the same run read 26 % more bytes from the stripe's drives than from one drive. `readahead_bench.py` (CPU only) then showed the page cache taking in 1.27 bytes for every byte asked of the stripe at 2 MiB chunks, 1.02 on rockolmo. These are readings made after the first numbers. The follow-up tests them in the loader, one run an arm (the first window's two runs agreed to 0.001 tok/s), every arm cold as before:

| arm | what changes |
|---|---|
| stripe | nothing: the first window's arm on the rebuilt binary (the build recompiled everything; the source differs only by the new switch, off here) |
| stripe, no read-ahead | `LLAMA_MOE_STREAM_FADV_RANDOM=1` (`patch_fadvise_random.py`) |
| stripe, no read-ahead, 512 KiB chunks | and `LLAMA_MOE_STREAM_READ_CHUNK_KB=512` |
| stripe, 512 KiB chunks | the chunk size alone, read-ahead as the volume has it |
| split, no read-ahead | the two-drive split with the switch |
| one drive, no read-ahead | rockolmo with the switch |
| stripe, O_DIRECT | `--moe-stream-direct`: the PR's own path, which drops the chunked reads, the overlap and the pinned staging |

- **F1.** With read-ahead off the stripe's drives read within 5 % of what one drive read (1,932 GB), down from 2,440 GB.
- **F2.** The stripe with read-ahead off is more than 3 % faster than the stripe as it is. I expect 1.10–1.15 tok/s, and 1.12–1.17 with 512 KiB chunks: **still at or under the split's 1.18.** The bench reads the stripe through the page cache at 9–10.6 GB/s whatever the chunk size, against 12.2–13.2 with O_DIRECT; the split's rockolmo carries two thirds of the bytes at 6.3 GB/s, which is 9.5 GB/s for the whole load. The two are the same speed.
- **F3.** The switch moves the one-drive and split arms by under 2 %: their read-ahead is 128 KiB.
- **F4, no expectation registered:** the PR's O_DIRECT path on the stripe. It reads at the drives' full rate but gives up the page cache's fifth of the bytes and the pinned uploads.
- Every text equals October's and every run has 119,977 misses, or the arm is void.

### Step 11, the third window: registered 2026-11-28 15:53, before it ran

Two things the follow-up window left open (its result is below), both readings made after its numbers:

- **The page cache gave the model 43 GB, not the ~100 GB the October notes assume.** `fincore` on the model's files during a run: 42–44 GB of a 120 GB cache. The rest was old work: 47 GB on the kernel's active list (r61's and r67's checkpoints and moments, read twice by the readouts), which the kernel does not shrink while the streamed model churns the inactive list. That is why every buffered arm today is ~10 % under October (one drive 0.93 against 1.04, the split 1.18 against 1.28): the cache served 20 % of the bytes asked, against 30 % then. `measure_mimo.py --free-cache` drops those files from the cache (the same `posix_fadvise` call as `--cold`, no root; 67 GB came free), so the model gets the whole tier.
- **The fastest arm was the PR's own O_DIRECT path, with pageable uploads at 3.2 ms a load.** `patch_direct_chunked.py` runs the chunked reads, the overlap and the pinned staging on the O_DIRECT descriptors (`LLAMA_MOE_STREAM_DIRECT_CHUNKED=1`). Gate, OLMoE on CPU at 24 slots: the text and the 3,296 misses are the same through the buffered chunked path, the PR's O_DIRECT path, and the new path at 2,048, 64 and 4 KiB chunks (`results/gate_20261128_direct_chunked/`; `results/olmoe_20261128_15*_cpu_direct_*` for the server arms against October's text). An O_DIRECT read lands in CUDA pinned memory on this machine (`~/tmp/moe_stripe/direct_into_pinned.py`).

The window, every arm cold and with the cache freed first (`stripe_window.py --free-cache`), one run an arm:

| arm | settings |
|---|---|
| one drive | step 10's best, as in the first window |
| split | the same |
| stripe, buffered | no read-ahead, 512 KiB chunks (the follow-up's best buffered arm) |
| stripe, O_DIRECT, the PR's path | `--moe-stream-direct` |
| stripe, O_DIRECT chunked | 2 MiB chunks, overlap, pinned |
| stripe, O_DIRECT chunked | 4 MiB chunks |

- **G1.** With the cache freed, the one-drive and split arms come back to October's cold numbers within 5 % (1.04 and 1.28 tok/s), and the drives' share of the bytes asked falls from 80 % to about 70 %.
- **G2.** The PR's O_DIRECT path repeats the follow-up's 1.32 tok/s within 2 %: it does not use the cache.
- **G3.** O_DIRECT chunked with pinned staging beats the PR's O_DIRECT path by more than 5 %. I expect 1.40–1.47 tok/s: the upload falls from 3.2 to about 2.3 ms a load and overlaps the reads.
- **G4.** The buffered stripe arm with the whole cache: I expect 1.30–1.40. Whether it passes O_DIRECT is open; I register no direction.
- S2's bar stays where it was: **1.50 tok/s is "as projected"** for any stripe arm.
- Every text equals October's and every run has 119,977 misses, or the arm is void.

### Step 11, result of the registered window (2026-11-28 14:21–14:56)

`results/stripe_window_20261128_142115.json`, six runs in the order A B C C B A. An arm's two runs agree to 0.001 tok/s and 0.01 ms of stall, so each row is both runs.

| arm | prompt / gen tok/s | against one drive | stall per layer-token | per load: read / upload / total | read from rockolmo / boot / new | of the bytes asked, from the drives |
|---|---|---|---|---|---|---|
| A, one drive | 0.93 / **0.929** | — | 15.12 ms | 11.07 / 2.32 / 13.40 ms | 1,932 / 0 / 0 GB | 80 % |
| B, two drives, split by tensor | 1.19 / **1.184** | +27 % | 11.75 ms | 8.06 / 2.48 / 10.56 ms | 1,294 / 634 / 0 GB | 79 % |
| C, the stripe | 1.06 / **1.045** | +12.5 % | 13.35 ms | 8.57 / 2.29 / 10.90 ms | 0 / 1,211 / 1,229 GB | **100.5 %** |

- **S1 holds.** All six texts equal October's tensor-split text (622 characters) and every run has 119,977 misses.
- **S2: BELOW THE SPLIT.** The stripe is 1.045 tok/s against the split's 1.184 and the projected 1.50. It is 12.5 % over one drive; the split is 27 %.
- **S3 holds.** Both members read in 340 of the 340 seconds sampled, and the bytes divide 50.4 / 49.6 %.
- **S4: the read wait fell by 23 %, not by half:** 11.07 → 8.57 ms a load.
- **My expectation of 1.40–1.55 was wrong.**
- **The stripe's drives read more bytes than the loader asked for.** The loader asks for the same 2,404 GB of experts in every arm. One drive read 1,932 GB of it and the page cache served the rest; the stripe's two members read 2,440 GB. That is the lead the follow-up window took.
- **Every arm is ~10 % under October's** (0.93 against 1.04 cold, 1.18 against 1.28). The third window finds why: the page cache.

### Step 11, the read-ahead (`readahead_bench.py`, CPU only, 2026-11-28 14:58–15:08; read after the first window's numbers)

One layer's misses (5 experts × 3 weights, 100 MB at their real offsets), read cold the way the patched loader reads them, 40 interleaved trials an arm (`results/readahead_20261128_150748.json`; the sweeps are `..._1506*.json`, `_150756`, `_150805`):

| volume | 2 MiB chunks, as opened | 2 MiB, no read-ahead | 512 KiB, as opened | 512 KiB, no read-ahead | O_DIRECT |
|---|---|---|---|---|---|
| rockolmo (read-ahead 128 KiB) | 6.2 GB/s, 1.02 cached per byte asked | 6.3 GB/s, 1.00 | 6.3, 1.02 | 6.4, 1.00 | 6.4–6.5 GB/s |
| the stripe (read-ahead 2,048 KiB) | **8.0 GB/s, 1.27** | 9.3 GB/s, 1.00 | 10.0, 1.05 | 10.4, 1.00 | 12.2–13.2 GB/s |
| three drives: `ffn_down` from rockolmo, gate and up from the stripe | 10.7 GB/s, 1.19 | 12.1, 1.00 | 12.3, 1.02 | 13.0, 1.00 | 17.0–18.0 GB/s |

- **On the stripe every 2 MiB chunk drags in bytes nobody asked for.** The md device's read-ahead window is 2 MiB, so the kernel follows each chunk with the next 2 MiB; at the end of a weight that is the neighbouring expert. The page cache takes in 1.27 bytes for every byte asked (1.44–1.49 at 4–8 MiB chunks). That matches the window: 2,440 GB read against the 1,932 GB one drive needed is ×1.26.
- **`posix_fadvise(POSIX_FADV_RANDOM)` on the descriptor stops it** (exactly 1.00), and so, nearly, does a chunk smaller than the window (1.03–1.05 at 512 KiB–1 MiB).
- **Through the page cache the stripe tops out near 10 GB/s whatever the chunk size or reader count; O_DIRECT gets the drives' 12–13 GB/s.** On one drive the two are within 4 %, because the drive is the limit there.
- **The split's layout is as fast as the buffered stripe.** Rockolmo carries two thirds of every load at 6.3 GB/s, which is 9.5 GB/s for the whole load, against the stripe's 9–10.6. So the stripe could not have beaten the split by much through the page cache.
- **Three drives is the layout that uses the new drive.** The two volumes hold the same files, so the bench could read each expert's `ffn_down` slab from rockolmo and its gate and up slabs from the stripe without any new copy: 12–13 GB/s buffered, 17–18 GB/s with O_DIRECT. Not run in the loader: it needs the split set's 377 GB on the stripe and its 177 GB `ffn_down` part on rockolmo.

`patch_fadvise_random.py` adds the switch to the loader (`LLAMA_MOE_STREAM_FADV_RANDOM=1`; buffered descriptors only; off = the loader as it was). The rebuild recompiled the whole tree (system headers have changed since October). Gate: OLMoE on CPU at 24 slots gives October's streamed text with the switch off and on (`results/olmoe_20261128_150135_cpu_fadv_off/`, `..._150206_cpu_fadv_on/`).

### Step 11, result of the follow-up window (2026-11-28 15:08–15:46)

`results/stripe_window_20261128_150835.json`, one run an arm, every arm cold. All seven texts equal October's; 119,977 misses each.

| arm | prompt / gen tok/s | stall per layer-token | per load: read / upload / total | read from the drives | of the bytes asked |
|---|---|---|---|---|---|
| stripe, as it is (the rebuilt binary) | 1.04 / 1.020 | 13.65 ms | 8.85 / 2.26 / 11.14 ms | 2,526 GB | 104 % |
| stripe, no read-ahead | 1.15 / 1.125 | 12.32 ms | 7.90 / 2.35 / 10.28 ms | 1,934 GB | 80 % |
| stripe, no read-ahead, 512 KiB chunks | 1.25 / **1.228** | 11.28 ms | 6.58 / 2.15 / 8.75 ms | 1,933 GB | 80 % |
| stripe, 512 KiB chunks | 1.22 / 1.199 | 11.56 ms | 6.83 / 2.12 / 8.97 ms | 2,049 GB | 84 % |
| split, no read-ahead | 1.19 / 1.172 | 11.84 ms | 8.02 / 2.49 / 10.53 ms | 1,934 GB | 80 % |
| one drive, no read-ahead | 0.94 / 0.922 | 15.19 ms | 11.05 / 2.31 / 13.38 ms | 1,934 GB | 80 % |
| stripe, O_DIRECT (the PR's path) | 1.33 / **1.320** | 10.52 ms | 7.50 / 3.18 / 10.68 ms | 2,430 GB | 100 % |

- **F1 holds.** With read-ahead off the stripe's drives read 1,934 GB, the same as one drive, down from 2,526 GB.
- **F2 holds in part, and my guess about the split was wrong.** Read-ahead off is +10 % (1.020 → 1.125); with 512 KiB chunks it is +20 % (1.228), which is **above the split** (1.172–1.184) by 4–5 %, not at or under it. The chunk size alone gets most of it (1.199), with no patch.
- **F3 holds.** The switch leaves the split and the one-drive arm where they were (−1.0 % and −0.8 % against the first window, which is the rebuilt binary: the stripe's own control is −2.4 %).
- **F4: the PR's O_DIRECT path is the fastest arm, 1.320 tok/s,** with none of our three read patches active, pageable uploads at 3.18 ms a load and no page cache. Its reads take 7.50 ms for a whole load's 20 MB times five in parallel: the drives' full 13 GB/s. In October O_DIRECT did not pay on one drive, because the drive was the limit either way and the cache served part of the misses for free.

### Step 11, result of the third window (2026-11-28 15:53–16:21)

`results/stripe_window_20261128_155336.json`, one run an arm, every arm cold with the page cache freed first. All six texts equal October's; 119,977 misses each. At the end of a buffered run the cache holds 115 GB of the model (43 GB before).

| arm | prompt / gen tok/s | stall per layer-token | per load: read / upload / total | read from the drives | of the bytes asked |
|---|---|---|---|---|---|
| one drive | 1.09 / **1.193** | 11.96 ms | 7.43 / 2.75 / 10.20 ms | 1,307 GB | 54 % |
| split | 1.34 / **1.412** | 9.94 ms | 5.78 / 2.94 / 8.74 ms | 1,308 GB | 54 % |
| stripe, buffered: no read-ahead, 512 KiB chunks | 1.38 / **1.450** | 9.64 ms | 5.05 / 2.68 / 7.77 ms | 1,280 GB | 53 % |
| stripe, O_DIRECT, the PR's path | 1.35 / 1.334 | 10.41 ms | 7.47 / 3.08 / 10.55 ms | 2,430 GB | 100 % |
| stripe, O_DIRECT chunked, 2 MiB, pinned | 1.43 / 1.416 | 9.79 ms | 6.08 / 2.01 / 8.09 ms | 2,430 GB | 100 % |
| stripe, O_DIRECT chunked, 4 MiB | 1.31 / 1.299 | 10.71 ms | 7.58 / 2.84 / 10.43 ms | 2,430 GB | 100 % |

- **G1 fails, upward.** The one-drive and split arms did not come back to October's 1.04 and 1.28; they passed them by 15 % and 10 % (1.193 and 1.412). The drives' share of the bytes asked fell to 54 %, not 70 %: with the whole cache the RAM tier serves 46 % of the bytes, against 20 % this morning and 30–38 % in October. October's cache was shared too (the paused mission's files), which nobody measured.
- **G2 holds.** The PR's O_DIRECT path repeats: 1.334 against 1.320 (+1.1 %).
- **G3 holds.** O_DIRECT chunked with pinned staging is 1.416, +6.1 % over the PR's path: uploads 3.08 → 2.01 ms a load, reads 7.47 → 6.08 ms. 4 MiB chunks lose it all (a 6.4 MiB weight is then two chunks).
- **G4: the buffered stripe is the fastest arm, 1.450 tok/s,** over my 1.30–1.40 and 2.4 % over O_DIRECT chunked. With 46 % of the bytes coming from RAM, giving up the page cache costs more than O_DIRECT's faster reads return.
- **No arm reaches the projected 1.50.** By S2's rule on this window's numbers the stripe is IN PART: 2.7 % over the split, 21.5 % over one drive.
- **Generation is faster than the prompt in the buffered arms** (1.45 against 1.38 on the stripe): each run starts cold and the cache fills during the 89 prompt tokens. A longer answer runs at the generation rate.

### Step 11: where it stands

| | one drive | split | stripe |
|---|---|---|---|
| October's best (steps 9–10), cache as it happened to be | 1.04–1.10 | 1.28 | — |
| today, October's settings, the cache as r67's readouts left it | 0.929 | 1.184 | 1.045 |
| today, the stripe's reads fixed, the same cache | 0.922 | 1.172 | 1.228 |
| today, the cache freed | **1.193** | **1.412** | **1.450** |

- **The stripe as it was set up is slower than the two-drive split** (1.045 against 1.184 tok/s), because the md device's 2 MiB read-ahead makes the kernel read 27 % more than the loader asks for at 2 MiB chunks. With read-ahead off and 512 KiB chunks it passes the split by 4–5 % on this morning's cache and by 2.7 % once the cache is freed.
- **The larger find is the page cache.** Freeing what other work left in it is worth +28 % on one drive, +19 % on the split and +18 % on the stripe, on any layout, with no patch. The best run is now **1.45 tok/s** against October's 1.28.
- **Striping did not give step 10's ~1.6 tok/s.** The projection halved the whole read wait. On the stripe the buffered read path tops out near 10 GB/s, not the drives' 13.8, and the read wait is now 5 ms of a 9.6 ms stall: the uploads (2.7 ms) and what the drives do not touch are as large.
- **The best configuration:** `stripe_window.py --free-cache --order stripe@fadv=1@chunk=512`, which is `measure_mimo.py --model /mnt/stream/mimo-v2.6-pro-rl/...-00001-of-00007.gguf --slots 16 --io-threads 8 --sm tensor --read-chunk-kb 512 --overlap --pinned --fadv-random --cold --free-cache`.

Levers, none run in the loader:
- **Three drives.** The CPU bench reads a cold layer 24 % faster with `ffn_down` on rockolmo and gate and up on the stripe (13.0 against 10.4 GB/s buffered). That is roughly 1.5–1.6 tok/s by the windows' stall arithmetic. It needs the split set's 377 GB on the stripe and its 177 GB `ffn_down` part on rockolmo: the operator's call.
- **The stripe's read-ahead set to 128 KiB** (`sudo blockdev --setra 256 /dev/md127`, not persistent) would fix the over-read for every reader, not only a patched loader. Not tried: it needs root.
- **The uploads** are now 2.0–2.9 ms of a ~9.7 ms stall, and the PCIe ceiling of step 7 (~3 tok/s under tensor split) is the next wall after the drives.

Left on disk: `/mnt/stream/mimo-v2.6-pro-rl/` (554 GB, a verified copy; the stripe is 54 % full). The build at `~/build/moe_stream/llama.cpp` now carries five patches (`patch_tensor_split.py`, `patch_chunked_reads.py`, `patch_upload_overlap.py`, `patch_fadvise_random.py`, `patch_direct_chunked.py`), each off unless its switch is set.

## Step 12: a third member on the CPU-lane drive (2026-11-28 evening)

The operator (2026-11-28): "Can you prepare a partition to stripe against on rockolmo drive? It is connected to the cpu bus instead of the preripherial bus like the other two and it could act as a third member."

**How the partition was made.** The first 4 TB drive was one ext4 filling the drive, with 2.96 TB on it and no second copy. Rather than shrink that filesystem in place, the operator chose to copy it to the empty `/mnt/rockolmo2` on the second 4 TB drive and swap the mounts (`~/tmp/rockolmo_member/`, its `README.txt` has the order):
- No root: a sha256 manifest of every file (977,402 entries, 2,956.8 GB), the copy (21 min), and the copy's manifest, identical to the original's.
- The operator's four stages, 17:23–17:57: the swap (the original kept read-only until checked), the check of the new `/mnt/rockolmo` against the manifest, the first drive repartitioned, the stripe rebuilt.

**The layout now.** The kernel's names are today's; the scripts go by serial.

| drive | lanes | partition 1 | partition 2 |
|---|---|---|---|
| first 4 TB SN850X (serial …0429, `nvme0n1`) | CPU, root port 00:06.0 | stripe member, 1,024,000,000 sectors | `/mnt/rockolmo2`, 3.2 TiB, empty |
| second 4 TB SN850X (serial …1399, `nvme1n1`) | chipset, 00:1b.0 | stripe member | `/mnt/rockolmo` (so `~/models` and `~/corpora`), 87 % full |
| 2 TB SN850X, the boot drive (`nvme2n1`) | chipset, 00:1a.0 | partition 5: stripe member | `/`, `/home` |

- `/mnt/stream` is an md RAID0 of the three members, 512 KiB chunks, ext4 with stride 128 and stripe width 384, 1.43 TiB. Its read-ahead is 3,072 KiB.
- The MiMo set was copied onto it again (110 s) and compared byte for byte (7 of 7 parts the same).
- **The one-drive and split arms have moved with `~/models`:** they now read from the second 4 TB drive, behind the chipset, where step 11 read them from the first one on CPU lanes. `measure_mimo.py` calls the drives `first4tb`, `boot` and `second4tb`; step 11's summaries call the 4 TB drives `rockolmo` and `new`.

**The CPU bench on three members** (`readahead_bench.py --volumes rockolmo,stripe`, 40 trials an arm, `results/readahead_20261128_18*.json`), one cold layer of 100 MB:

| | 2 MiB chunks, as opened | 2 MiB, no read-ahead | 512 KiB, no read-ahead | 1 MiB, no read-ahead | O_DIRECT, 2 MiB |
|---|---|---|---|---|---|
| the stripe, two members (step 11) | 8.0 GB/s, 1.27 cached per byte asked | 9.3 | 10.4 | 10.2 | 12.8 |
| the stripe, three members | 10.7 GB/s, 1.03 | 10.8 | **12.7** | 12.0 | **18.6** |
| one drive (`/mnt/rockolmo`, now the second 4 TB) | 6.4, 1.02 | 6.4 | 6.5 | 6.5 | 6.7 |

- O_DIRECT scales with the members: 18.6 GB/s is 2.8 drives' worth. Through the page cache the third member adds about a fifth.
- With a 3 MiB read-ahead window the 2 MiB chunks no longer drag a second window in behind them (1.03 cached per byte asked, 1.27 on two members' 2 MiB window).

**The window, registered 2026-11-28 18:04 before it ran.** Every arm cold with the page cache freed (`stripe_window.py --free-cache`), one run an arm, the settings of step 11's third window:

| arm | settings |
|---|---|
| one drive | step 10's best; now on the second 4 TB drive |
| split | the same; `ffn_down` on the boot drive, the rest on the second 4 TB drive |
| stripe, buffered | no read-ahead, 512 KiB chunks |
| stripe, O_DIRECT chunked | 2 MiB chunks, overlap, pinned |
| stripe, O_DIRECT chunked | 1 MiB chunks |
| stripe, O_DIRECT, the PR's path | `--moe-stream-direct` |
| stripe, October's settings | 2 MiB chunks, read-ahead as the volume has it |

- **H1, the controls.** One drive and the split repeat step 11's third window within 3 % (1.193 and 1.412 tok/s), although they moved to the other 4 TB drive.
- **H2, O_DIRECT chunked.** Three members beat two (1.416) by more than 5 %. I expect **1.60–1.75 tok/s**: the read wait of 6.08 ms a load should fall to about 4.2 ms at the bench's rate, and the stall from 9.8 to about 7.9 ms.
- **H3, buffered.** I expect **1.50–1.60**, up from 1.450: the bench's 12.7 against 10.4 GB/s on the 54 % of bytes that come from the drives.
- **H4.** At least one stripe arm reaches 1.50 tok/s, step 11's "as projected" bar. I expect O_DIRECT chunked to be the fastest arm; which of the two wins is the open question.
- **H5.** All three members read at once in at least 90 % of the seconds any reads, and each carries 31–36 % of the bytes.
- Every text equals October's and every run has 119,977 misses, or the arm is void.

### Step 12, result of the window (2026-11-28 18:05–18:34)

`results/stripe_window_20261128_180455.json`, seven runs. Every text equals October's; 119,977 misses each.

| arm | prompt / gen tok/s | stall per layer-token | per load: read / upload / total | read from the drives | of the bytes asked |
|---|---|---|---|---|---|
| one drive (now the second 4 TB) | 1.12 / 1.222 | 11.67 ms | 7.22 / 2.78 / 10.02 ms | 1,294 GB | 53 % |
| split | 1.32 / 1.387 | 10.12 ms | 5.88 / 2.81 / 8.71 ms | 1,294 GB | 53 % |
| stripe, buffered: no read-ahead, 512 KiB chunks | 1.49 / 1.537 | 9.03 ms | 4.50 / 2.91 / 7.44 ms | 1,266 GB | 52 % |
| stripe, O_DIRECT chunked, 2 MiB | 1.74 / 1.727 | 7.94 ms | 4.60 / 2.16 / 6.77 ms | 2,430 GB | 100 % |
| stripe, O_DIRECT chunked, 1 MiB | 1.79 / **1.774** | 7.72 ms | 4.18 / 1.90 / 6.09 ms | 2,430 GB | 100 % |
| stripe, O_DIRECT, the PR's path | 1.56 / 1.547 | 8.91 ms | 5.51 / 3.50 / 9.02 ms | 2,430 GB | 100 % |
| stripe, October's settings | 1.40 / 1.466 | 9.53 ms | 5.23 / 3.07 / 8.34 ms | 1,307 GB | 54 % |

- **H1 holds.** The controls repeat on the other 4 TB drive: one drive 1.222 against 1.193 (+2.4 %), the split 1.387 against 1.412 (−1.8 %).
- **H2 holds.** O_DIRECT chunked on three members is 1.727 tok/s at 2 MiB, +22 % over two members' 1.416 and inside my 1.60–1.75. At 1 MiB chunks it is 1.774, just over it.
- **H3 holds.** Buffered is 1.537, +6 % over two members' 1.450.
- **H4 holds.** Four of the five stripe arms pass 1.50; O_DIRECT chunked is the fastest, 15 % over buffered. The order of step 11 has turned over: with two members the page cache's 46 % was worth more than O_DIRECT's faster reads, with three it is not.
- **H5 holds.** All three members read in every second sampled, a third of the bytes each (810 GB a member under O_DIRECT, at 3.9 GB/s each while busy).
- **Untuned, the three-member stripe is 1.466**, about what two members reached tuned. Its 3 MiB read-ahead no longer over-reads at 2 MiB chunks (54 % of the bytes from the drives, as on one drive).

**The chunk size under O_DIRECT** (run after the window's numbers, not registered; one run each, `results/stripe_window_20261128_183439.json`, `_184526`, `_185221`; every text October's, 119,977 misses each):

| chunk | gen tok/s | stall per layer-token | per load: read / upload / total |
|---|---|---|---|
| 2 MiB (the window) | 1.727 | 7.94 ms | 4.60 / 2.16 / 6.77 ms |
| 1 MiB (the window) | 1.774 | 7.72 ms | 4.18 / 1.90 / 6.09 ms |
| 512 KiB | 1.799 | 7.61 ms | 3.83 / 1.85 / 5.69 ms |
| 256 KiB | 1.829 | 7.47 ms | 3.59 / 1.84 / 5.45 ms |
| **128 KiB** | **1.851** | 7.37 ms | 3.47 / 1.85 / 5.33 ms |
| 64 KiB | 1.707 | 8.03 ms | 3.89 / 1.82 / 5.72 ms |

- **128 KiB is the best chunk: 1.851 tok/s.** It is the drives' largest single request (`max_sectors_kb` 128), so each read is one request to one member. Below it the stall grows again: 64 KiB is 1,500 reads a layer and the queue costs more than the reads save.
- At 1 MiB, 64 readers instead of 32 is worse (1.729) and 16 I/O threads instead of 8 changes nothing (1.774).

**Where it stands** (generation tok/s, 256 greedy tokens, 16 slots, tensor split):

| | tok/s | against October's best |
|---|---|---|
| October's best: two drives, split by tensor | 1.28 | — |
| this morning, the two-member stripe as it was set up | 1.045 | −18 % |
| two-member stripe, reads fixed, page cache freed | 1.450 | +13 % |
| three-member stripe, buffered | 1.537 | +20 % |
| three-member stripe, O_DIRECT chunked, 1 MiB, pinned (the window) | 1.774 | +39 % |
| **three-member stripe, O_DIRECT chunked, 128 KiB, pinned** | **1.851** | **+45 %** |

- **The best configuration:** `stripe_window.py --order stripe@dchunk=1@chunk=128`, which is `measure_mimo.py --model /mnt/stream/mimo-v2.6-pro-rl/...-00001-of-00007.gguf --slots 16 --io-threads 8 --sm tensor --read-chunk-kb 128 --overlap --pinned --direct-chunked --cold`. Under O_DIRECT the page cache plays no part, so `--free-cache` does not matter to this arm.
- **A token now costs 540 ms:** 69 layers × 7.4 ms of stall plus ~32 ms of compute. Of the stall, 3.5 ms is the read wait and 1.9 ms the upload.
- **A 1,000-token answer is about 9 minutes,** against 13 at October's best.
- **What is left on the read side:** the three members deliver 18.6 GB/s to O_DIRECT (2.8 drives' worth), and they ran at 4.1 GB/s each while busy, so the drives idle about a third of the time between layers. The uploads and the gaps between a layer's router and its reads are now as large as the reads.

## Step 13: four more levers, one at a time (2026-11-28 night)

The operator (2026-11-28), after I listed what I saw left: "Implement 1-4 itteratively testing between implementations." The four, in my order: (1) upload a split slab to both GPUs at once, (2) a RAM cache in front of the O_DIRECT reads, (3) the cheap knobs, (4) io_uring in place of the blocking reader threads. Every arm below is the three-member stripe, O_DIRECT chunked at 128 KiB, overlap, pinned, 16 slots, 8 I/O threads, 32 readers, cold, 256 greedy tokens, unless it says otherwise. The base is step 12's best: 1.851 tok/s, 7.37 ms of stall a layer-token (read wait 3.47 ms and upload 1.85 ms a load).

**Where the 540 ms of a token goes** (the base run, `results/mimo_measure_20261128_184846_stripe-dchunk-1-chunk-128/`): 509 ms waiting on loads and 32 ms of compute. A layer moves 102 MB; at the drives' 18.6 GB/s that is 5.5 ms of the 7.4. The drives averaged 13 GB/s over the run and each card's link 7.4 GB/s, about 60 % of what a Gen4 x8 link carries.

### Lever 3, the knobs (`results/stripe_window_20261128_190613.json`; run first because it needed no code, not registered)

| arm | gen tok/s | stall | per load: read / upload / total |
|---|---|---|---|
| the base again | 1.850 | 7.37 ms | 3.47 / 1.85 / 5.34 ms |
| 16 readers | 1.565 | 8.79 ms | 4.38 / 1.82 / 6.21 ms |
| 48 readers | 1.835 | 7.43 ms | 3.53 / 1.85 / 5.40 ms |
| 16 I/O threads | 1.849 | 7.37 ms | 3.47 / 1.85 / 5.33 ms |
| 17 slots | **1.879** | 7.26 ms | 3.43 / 1.85 / 5.29 ms |

- The base repeats to 0.05 % (540.49 against 540.30 ms a token).
- **32 readers and 8 I/O threads stay.** With 128 KiB chunks a blocking reader is one request in flight, so 16 readers starve the drives (−15 %); 48 gain nothing.
- **A 17th slot fits and is worth +1.6 %:** 117,956 misses instead of 119,977, with 2.0 GB of VRAM left at the end (3.3 GB at 16). An 18th would leave about 0.6 GB. The text is unchanged.

### Lever 1, both cards at once: registered 2026-11-28 19:26 before its window

Found by reading the code: `ggml_backend_meta_buffer_set_tensor` walks the devices in turn, and each device's copy is a `cudaMemcpy2DAsync` followed at once by `cudaStreamSynchronize`. A slab's first half goes to GPU 0, the call waits, then the second half goes to GPU 1. `patch_parallel_upload.py` (`GGML_META_PARALLEL_SET=1`) makes the calling thread do the first device's copies while a helper thread kept per calling thread does the other's; the call returns when both are done.

- Gate: gpt-oss-20b under `-sm tensor`, streaming with real misses at 8 slots and `-ub 1`, gives its baseline's text with the switch off and on (`results/olmoe_20261128_192336_tensor_gptoss_pup_off/`, `..._192506_tensor_gptoss_pup_on/`); the streamed arm is 19.3 → 21.0 tok/s there.
- **Registered:** the upload falls from 1.85 ms a load to under 1.3 ms, and generation rises by more than 3 %. I expect **1.94–2.03 tok/s** (+5 to +10 %). The text is October's and the misses 119,977, or the arm is void.

### Lever 1, result (2026-11-28 19:27–19:40, `results/stripe_window_20261128_192653.json`)

| arm | gen tok/s | stall | per load: read wait / upload / total |
|---|---|---|---|
| the base, on the rebuilt binary | 1.845 | 7.40 ms | 3.47 / 1.86 / 5.35 ms |
| both cards at once | **1.883** | 7.25 ms | 4.11 / 0.95 / 5.07 ms |
| both cards at once, 256 KiB chunks | 1.888 | 7.22 ms | 4.19 / 0.96 / 5.16 ms |
| both cards at once, 17 slots | 1.874 | 7.23 ms | 4.07 / 1.01 / 5.10 ms |

Every text is October's; 119,977 misses (117,956 at 17 slots).

- **The upload halves, as registered:** 1.86 → 0.95 ms a load.
- **Generation gains 2.1 %, not the 3 % registered, and not my 5–10 %.** The stall fell by only 0.15 ms. With the overlap of step 9 an upload already ran while the readers fetched the next weight, so most of it was off the critical path. The worker now gets back to waiting sooner, which is why its read wait reads higher (3.47 → 4.11 ms) while the load's total falls by 0.28 ms.
- **The drives are the critical path:** a layer's 102 MB at 18.6 GB/s is 5.5 ms, and a load's total is 5.1 ms. Only fewer bytes from the drives moves that, which is lever 2.
- 256 KiB chunks and 128 KiB are level with it on (0.3 %). The 17-slot arm is level with 17 slots without it (1.879): its gain there is inside the 0.3 % that a rebuild moved the base.
- The switch stays on for the levers that follow.

### Lever 2, a RAM cache in front of the O_DIRECT reads: registered 2026-11-28 19:41 before its window

`patch_ram_cache.py` (`LLAMA_MOE_STREAM_RAM_CACHE_GB=<n>`): the loader keeps the slabs of the experts it loaded last in pinned host memory, one slot of 20.08 MiB per (layer, expert), the least recently used slot reused. A load whose expert is held uploads straight from its slot and reads nothing. Any other load reads into a slot in place of the worker's staging, so a first read costs no extra copy. Blocks of about 1 GiB are pinned at load.

- Gate, OLMoE on CPU at 24 slots (`results/gate_20261128_ram_cache/`): the buffered text, with the same 3,296 misses, through O_DIRECT with a cache of 7 slots (0 hits of 3,977 loads; loads fall back to the staging when every slot is busy), 78 slots (164 hits), 1,044 slots (everything fits: 3,047 hits, 77 %), buffered with 78 slots, and 4 KiB chunks with 78 slots.
- The window: the base with both cards at once, then caches of 32, 64 and 96 GiB (this machine has 123 GiB; 96 leaves about 16 for everything else). Every run starts with the cache empty, as every buffered run started with the page cache evicted.
- **Registered:** at 96 GiB the cache serves 40–48 % of the loads over the cold 344-token run (the page cache's 115 GB served 46 % of the bytes), and generation is at least 15 % over the base, **2.17 tok/s or more; I expect 2.2–2.5.** At 32 GiB I expect about 2.0 and at 64 about 2.2. Texts and misses as always.
- What would make it fall short: the uploads. A hit skips the read but its 20 MB still crosses PCIe, and at about 4 ms of link time a layer for both cards the uploads become the critical path as the reads shrink.

### Lever 2, result (2026-11-28 19:41–19:54, `results/stripe_window_20261128_194147.json`)

| arm | gen tok/s | stall | per load: read wait / upload / total | read from the drives | loads served from RAM |
|---|---|---|---|---|---|
| the base with both cards at once | 1.885 | 7.26 ms | 4.11 / 0.95 / 5.08 ms | 2,430 GB | — |
| RAM cache 32 GiB (1,710 slots) | 2.077 | 6.50 ms | 3.29 / 1.21 / 4.50 ms | 2,054 GB | 15.6 % |
| RAM cache 64 GiB (3,421 slots) | 2.318 | 5.83 ms | 2.45 / 1.72 / 4.18 ms | 1,653 GB | 32.3 % |
| RAM cache 96 GiB (5,131 slots) | **2.500** | 5.40 ms | 1.85 / 2.20 / 4.06 ms | 1,350 GB | 45.0 % |

Every text is October's; 119,977 misses each. A slot is 19.16 MiB (the 20.08 in the registration was MB).

- **As registered.** At 96 GiB the cache serves 45.0 % of the loads (40–48 % registered) and generation is 2.500 tok/s, +32.6 % over the base (2.17 or more registered; 2.2–2.5 expected). 32 and 64 GiB land on the 2.0 and 2.2 expected (2.08 and 2.32).
- **Every 32 GiB of cache is worth about 0.2 tok/s,** and the curve has not flattened at 96: more RAM would give more. 96 GiB is what this machine can pin with room left for everything else.
- **The uploads are now the critical path, as the registration warned.** The read wait a load fell from 4.11 to 1.85 ms, and the upload rose from 0.95 to 2.20 ms: hits arrive together and queue on the two links. A layer's 102 MB still crosses PCIe whatever RAM holds, and at the cards' x8 links that is about 4 ms of the 5.4 ms stall.
- **Pinning takes time at load:** 5 s for 32 GiB, 10 s for 64, 31 s for 96. It is outside the token timings.
- **A token is 400 ms** (69 × 5.4 ms of stall plus ~28 ms), so a 1,000-token answer is 6.7 minutes. A run that goes on past 256 tokens should do better: 16 % of this run's loads were first-ever reads, which no cache can serve.

### Lever 4, io_uring in place of the reader threads: registered 2026-11-28 19:57 before its window

`patch_uring.py` (`LLAMA_MOE_STREAM_URING=1`): each I/O worker owns an io_uring. A load's chunks are queued as read requests and submitted together; the worker waits for completions on its ring and uploads each weight as its chunks come in. No reader thread handles the load, and up to 512 of its requests are in flight at once (the pool allowed 32 in all).

- The operator allowed installing the headers; sudo still wants a password from me, so `liburing-dev` 2.14-1 was fetched with `apt-get download` and unpacked under `~/build/moe_stream/liburing-dev/root` (the installed `liburing2` is the same version). The build takes the headers from there (`-DLLAMA_MOE_STREAM_URING_ROOT=…`) and links the system's `liburing.so.2`.
- Gate, OLMoE on CPU at 24 slots (`results/gate_20261128_uring/`): the buffered text and the same 3,296 misses through O_DIRECT with io_uring, with the RAM cache, buffered with io_uring, at 4 KiB chunks (more requests than fit in flight at once) and without the overlap. At 4 KiB chunks a load's reads take 1.8 ms through the ring, against 6.4 ms through the reader pool this afternoon.
- The window: with no RAM cache (the drives are the critical path) and with 96 GiB (the uploads are), each against the reader pool; then other chunk sizes through the ring.
- **Registered:** more than 1 % in either regime counts as paying. I expect **+2 to +6 % with no RAM cache** and **0 to +3 % with 96 GiB**, where only 55 % of the loads read at all. Texts and misses as always.

### Lever 4, result of the first try (2026-11-28 19:57–20:17, `results/stripe_window_20261128_195702.json`)

| arm | gen tok/s | stall | per load: read wait / upload / total |
|---|---|---|---|
| reader pool, no RAM cache | 1.885 | 7.24 ms | 4.10 / 0.95 / 5.06 ms |
| a ring per worker, no RAM cache | 1.797 | 7.61 ms | 5.96 / 1.61 / 7.58 ms |
| reader pool, 96 GiB | 2.510 | 5.38 ms | 1.84 / 2.20 / 4.05 ms |
| a ring per worker, 96 GiB | 2.428 | 5.58 ms | 2.59 / 2.31 / 4.91 ms |
| a ring per worker, 96 GiB, 64 KiB chunks | 2.426 | 5.58 ms | 2.58 / 2.31 / 4.89 ms |
| a ring per worker, 96 GiB, 512 KiB chunks | 2.424 | 5.58 ms | 2.62 / 2.32 / 4.94 ms |

Every text is October's; 119,977 misses each; the cache serves the same 45.0 % of loads.

- **It does not pay: −4.7 % with no RAM cache and −3.3 % with 96 GiB.** I expected +2 to +6 % and 0 to +3 %. Both were wrong.
- **Why, read after the numbers:** the order the reads finish in matters more than the threads they run on. The pool takes chunks from one queue in order, 32 at a time, so a layer's loads finish one after another and each uploads while the next is still being read. With a whole load in flight on every worker's ring, all of a layer's loads finish together and their uploads queue up behind the reads: a load's total goes from 5.06 to 7.58 ms.
- The chunk size stops mattering through the ring (64, 128 and 512 KiB are within 0.2 %), which is the per-chunk thread cost gone. That was the part the lever was meant to buy, and it is small.

**Second try, registered 2026-11-28 20:18 before its window:** `patch_uring_fifo.py` (`LLAMA_MOE_STREAM_URING=2`) keeps the pool's order and removes only its threads. One thread takes chunk reads from the same queue in the same order and keeps `LLAMA_MOE_STREAM_READ_THREADS` of them in flight on one ring. Gate (`results/gate_20261128_uring/fifo_*`): the buffered text and misses through O_DIRECT, with the RAM cache, buffered, and with 4 KiB chunks at 3 in flight. **Registered:** at 32 in flight it is within 1 % of the pool either way (the order is the same, and the first try showed the thread cost is small); a wider window of 64 or 128 is the open question, and more than 1 % over the pool would count as paying.

### Lever 4, result of the second try (2026-11-28 20:18–20:37, `results/stripe_window_20261128_201836.json`)

| arm | gen tok/s | stall | per load: read wait / upload / total |
|---|---|---|---|
| reader pool, 96 GiB | 2.510 | 5.38 ms | 1.84 / 2.19 / 4.05 ms |
| one ring in queue order, 32 in flight, 96 GiB | 2.489 | 5.41 ms | 1.83 / 2.22 / 4.05 ms |
| … 64 in flight | 2.467 | 5.46 ms | 1.93 / 2.19 / 4.12 ms |
| … 128 in flight | 2.443 | 5.53 ms | 2.04 / 2.21 / 4.25 ms |
| one ring in queue order, 32 in flight, no RAM cache | 1.875 | 7.27 ms | 4.11 / 0.96 / 5.08 ms |
| … 64 in flight | 1.866 | 7.31 ms | 4.25 / 0.99 / 5.25 ms |

Every text is October's; 119,977 misses each.

- **As registered at 32 in flight: level with the pool** (−0.8 % with the cache, −0.5 % without, against 1.885).
- **A wider window is worse, not better** (−1.7 % at 64, −2.7 % at 128): more in flight means more of a layer's loads overlapping, the first try's loss in small.
- **Lever 4 does not pay. The reader pool of 32 blocking threads stays.** What it leaves behind is the reason: on this path the order reads finish in is worth more than how they are issued. Both switches stay in the build, off.

### Step 13, the last window and where it stands (2026-11-28 20:37–20:47, `results/stripe_window_20261128_203658.json`)

| arm | gen tok/s | stall | per load: read wait / upload / total | loads served from RAM |
|---|---|---|---|---|
| everything that paid, 17 slots, 256 tokens | **2.543** | 5.31 ms | 1.85 / 2.15 / 4.02 ms | 44.5 % |
| the same, 1,024 tokens | **2.570** | 5.20 ms | 1.73 / 2.26 / 4.00 ms | 47.2 % |

The 256-token text is October's (117,956 misses, as at 17 slots before). The 1,024-token text begins with it and runs on for 2,429 characters, still reasoning. 1.6 GB of VRAM is left at 17 slots.

| what | gen tok/s | against the step before |
|---|---|---|
| step 12's best: three-member stripe, O_DIRECT chunked at 128 KiB | 1.851 | — |
| lever 1, both cards at once | 1.885 | +2 % |
| lever 2, a 96 GiB RAM cache | 2.510 | +33 % |
| lever 3, a 17th slot | 2.543 | +1.3 % |
| lever 4, io_uring | not used | −0.5 to −4.7 % |
| sustained over 1,023 generated tokens | 2.570 | |

- **MiMo runs at 2.5 tok/s, twice October's best of 1.28** and 2.4 times this morning's stripe as it was set up (1.045).
- **A 1,024-token answer takes 6.6 minutes of generation** (467 s of wall with the load, 31 s of it pinning the cache, and the 89-token prompt). October's 1,023-token run took 1,473 s.
- **The best configuration:** `stripe_window.py --order stripe@dchunk=1@chunk=128@pup=1@ram=96@slots=17`, which is `measure_mimo.py --model /mnt/stream/mimo-v2.6-pro-rl/...-00001-of-00007.gguf --slots 17 --io-threads 8 --sm tensor --read-chunk-kb 128 --read-threads 32 --overlap --pinned --direct-chunked --parallel-upload --ram-cache-gb 96 --cold`.
- **A token is 393 ms:** 69 layers × 5.3 ms of stall plus ~27 ms of compute.
- **The uploads are the wall now.** A layer's ~100 MB crosses two PCIe 4.0 x8 links, about 4 ms of the 5.3 ms stall; each card's link ran at a median 10 GB/s of the 12.7 it peaked at. The drives are down to 2.7 GB/s each, 40 % of what they can do.
- **What is left, none of it exact and free:** fewer misses (more slots means shrinking the always-loaded weights, which changes the output), more RAM for the cache (about 0.2 tok/s per 32 GiB, not yet flattening), or fewer tokens an answer.
- **What I got wrong on the way:** lever 1's size (+2 %, not +5 to +10: the uploads were already hidden behind the reads) and lever 4's sign (io_uring loses 3–5 % when it puts a whole load in flight, because the loads then finish together and their uploads bunch up). Lever 2 landed where registered.

The build at `~/build/moe_stream/llama.cpp` now carries nine patches, each off unless its switch is set: `patch_tensor_split.py`, `patch_chunked_reads.py`, `patch_upload_overlap.py`, `patch_fadvise_random.py`, `patch_direct_chunked.py`, `patch_parallel_upload.py`, `patch_ram_cache.py`, `patch_uring.py`, `patch_uring_fifo.py`. It is configured with `-DLLAMA_MOE_STREAM_URING_ROOT=$HOME/build/moe_stream/liburing-dev/root`.

## Step 14: the DFlash drafter on the streamed model (2026-11-28 night)

The operator (2026-11-28): "Is it possible to use the built in dflash drafter on this setup? If so I would like to see if it speeds or slows the model."

**It is possible.** What it took:
- **The drafter** is a sidecar in the model's repository, not in the weights already on disk: `dflash-MiMo-V2.6-Pro-RL-Q8_0.gguf`, 4.94 GB, downloaded beside the weights. Five blocks of width 6144, a block of 8 tokens, reading the target's hidden states at layers 1, 16, 32, 48 and 70. This build has `--spec-type draft-dflash` (it lives in `llama-server`, so the harness is `measure_spec.py`, server-based).
- **Two tokens in a pass, no more.** Step 3's note that speculation "needs batches, which need 24 slots" was too strong. A micro-batch runs in one pass when its tokens cannot need more distinct experts than the cache has slots (`n_tokens × 8 ≤ slots`, `llama-graph.cpp`); only above that does it need waves and 24 slots. With 16 slots, `-ub 2` verifies two tokens in a pass. A longer draft is verified two at a time, pass after pass.
- **The drafter runs on the CPU.** At 16 slots 3.0 GB of VRAM is free and the drafter is 4.9 GB.
- **A crash, and its workaround.** With the drafter attached the server segfaulted at the first token after the prompt: `ggml_backend_meta_get_split_state` (the two-card tensor split) derives a tensor's split by recursing through its sources when the target's graph is rebuilt, about 40 KB of stack a level, and ran through the 8 MB stack 208 levels down (`results/dflash_crash_20261128/`). It is deep, not endless: with the stack limit lifted for the server (`RLIMIT_STACK`, in the harness) it runs. Nothing in the streaming code is involved.
- `patch_stats_at_exit.py` (`LLAMA_MOE_STREAM_STATS_AT_EXIT=1`) makes the loader print its statistics when the server exits; `llama-server` never prints them otherwise.
- Smoke, 16 tokens at `--spec-draft-n-max 1`: 7 tokens drafted, 7 accepted.

**The window, registered 2026-11-28 21:40 before it ran.** Step 13's best streaming configuration in every arm, each cold, 256 greedy tokens of the same chat turn through `llama-server`:

| arm | slots | `-ub` | drafter |
|---|---|---|---|
| base | 17 | 1 | none: step 13's best, to tie this harness to `llama-completion`'s 2.543 |
| base16 | 16 | 1 | none: the base the drafter arms are read against |
| ub2 | 16 | 2 | none |
| dflash1 / dflash3 / dflash7 | 16 | 2 | DFlash on the CPU, at most 1 / 3 / 7 drafted tokens a step |
| dflash1ub1 | 16 | 1 | DFlash, verified one token a pass |
| dflash1g3 | 16 | 2 | DFlash with three of its five blocks on the second card, if they fit |

- "Speeds" is more than 2 % over base16, "slows" more than 2 % under.
- **I expect it to be level or slower: −15 % to +3 % at one drafted token, and slower still at 3 and 7.** Two reasons. First, the cost of a token here is loading its experts, and that does not batch: the prompt ran two tokens a pass at 393–402 ms a token against ~410–418 one at a time, so the most a perfect drafter can return is about 5 %. Second, a drafted token is verified with a full expert load before anyone knows whether it is accepted, so every rejection is a wasted load.
- `ub2` without a drafter is within 1 % of base16. Verified one token a pass, the drafter can only cost.
- Two tokens in a pass change the float order, so a drafter arm's text may leave the base's after a while; how far they agree is recorded.

### Step 14, result (2026-11-28 21:40–22:13, `results/spec_window_20261128_214009.json` and `_215630.json`)

The first window's three longer arms aborted on a setting of mine: the drafter attends over its whole block, so its own micro-batch must hold the block (`--spec-draft-n-ubatch 8`); left at the target's `-ub` it asserts as soon as it drafts more than one token. The second window reran them with it set, and `dflash1` again (2.232 against 2.237).

| arm | gen tok/s | against base16 | drafted / accepted | accepted by position | target passes | expert loads |
|---|---|---|---|---|---|---|
| base, 17 slots | 2.540 | | — | | 345 | 118,634 |
| **base16** | **2.504** | — | — | | 345 | 120,692 |
| ub2, no drafter | 2.424 | −3.2 % | — | | 300 | 122,554 |
| DFlash, 1 drafted token | 2.232 | **−10.9 %** | 138 / 117 | 85 % | 184 | 131,631 |
| DFlash, 1 token, two of its blocks on the second card | 2.296 | −8.3 % | 138 / 117 | 85 % | 184 | 131,631 |
| DFlash, up to 3 | 1.952 | −22.1 % | 251 / 171 | 85 / 67 / 52 % | 214 | 151,328 |
| DFlash, up to 7 | 1.404 | −43.9 % | 426 / 194 | 82 / 61 / 53 / 34 / 31 / 31 / 26 % | 290 | 206,298 |
| DFlash, 1 token, verified one token a pass | 2.098 | −16.2 % | 143 / 111 | 78 % | 378 | 131,277 |

- **The harness agrees with `llama-completion`:** base is 2.540 through the server, 2.543 in step 13.
- **DFlash slows the model in every arm, as registered** (−15 % to +3 % expected at one drafted token; −10.9 % measured, −8.3 % with part of the drafter on a card; slower still at 3 and 7).
- **The drafter is not the problem.** 85 % of its first tokens are accepted, and at 7 it lands 4.2 tokens a step. On a model that fits in VRAM that is a large speedup.
- **Why it cannot pay here:** a token's cost on this setup is loading its experts, and that does not get cheaper when two tokens share a pass. One token is 399 ms; a pass with two is 777 ms, 1.95 times as much. Even a drafter that was always right and cost nothing would gain 2.7 %.
- **And a wrong draft is paid for in full.** Its experts are read and uploaded before anyone knows it is wrong: 9 % more loads at one drafted token, 25 % at three, 71 % at seven. The drafting itself is cheap, 52 ms a step on the CPU and 34 ms with two blocks on a card.
- **`ub2` without a drafter is 3.2 % under base16, not within the 1 % registered.** Its text leaves the base's at the fourth character: processing the prompt two tokens a pass changes the float order, and from there it is another answer with other experts. The DFlash arms at `-ub 2` follow the base's text for 236 of 615 characters; verified one token a pass the text is the base's to the end.
- **MTP, the other sidecar, would meet the same arithmetic:** what limits it is the target's verification, not the drafter.

## Step 15: an independent drafter on the card (2026-11-28 late)

The operator (2026-11-28): "Does Mimo v2.6 pro have a drafter style that is fully independent and could sit on the gpu? Something like running qwen 3.5 0.9B in tensor between the cards?", and after my answer that it could be done and would lose: "Let's measure it anyway just to see how much worse the option is. Unsloth Q8 version should work well."

**The drafter.**
- MiMo ships none of this kind: its DFlash and MTP sidecars both read the target's hidden states. An independent one is `--spec-type draft-simple` with any small model that shares the target's tokenizer.
- **Qwen 3.5 does not share it.** Unsloth publishes the small one as `Qwen3.5-0.8B` (there is no 0.9B). Its vocabulary is another one: 248,320 tokens under the `qwen35` pre-tokenizer, with ids apart from MiMo's from 280 on (152,295 of the 152,576 shared ids hold other text). It could draft for MiMo only through a text translation layer, which this build does not have. Its Q8 file (0.8 GB) is on disk at `~/models/qwen3.5-0.8b/`, unused.
- **Qwen3-0.6B does.** MiMo's tokenizer is the Qwen 2 / 3 one (`qwen2`, EOS 151,645). `unsloth/Qwen3-0.6B-GGUF`, `Qwen3-0.6B-Q8_0.gguf` (0.64 GB, 28 layers of width 1024, `~/models/qwen3-0.6b/`) has the same text and type for every id below 151,669; six ids differ (MiMo's audio and video markers where Qwen3 has padding) and MiMo has 640 more. This is the drafter measured.
- `patch_spec_vocab_shared.py` (`LLAMA_SPEC_VOCAB_SHARED_N=151669`): the build's check wants the two vocabularies equal and within 128 tokens in size; with the switch only the ids below the given one are compared. The output is safe either way, since a drafted token is accepted only when it is the target's own next token.
- It fits on a card: on CUDA1 it takes about 1.5 GB of the 2.1 GB free there at 16 slots. Smoke, 24 tokens: 13 drafted, 9 accepted, 3 ms a draft step.

**The window, registered 2026-11-28 22:29 before it ran.** The arms of step 14, the drafter exchanged: base16 again for this window, then Qwen3-0.6B with at most 1, 3 and 7 drafted tokens a step, one drafted token with the drafter across both cards, one drafted token offered only when the drafter gives it a probability of 0.90 or 0.95, and one drafted token verified one token a pass.

- **I expect every arm under base16, and under DFlash at the same setting.** At one drafted token: 60–72 % accepted and **−12 to −22 %** (DFlash: 85 % and −10.9 %). At 3 and 7: −30 % and worse. Where the drafter sits changes nothing I can measure: its step is 3 ms of an 800 ms pass.
- With the probability floor it drafts less and is right more often, so it should lose less: −3 to −10 %. Step 14's arithmetic says it needs about 95 % of its offered drafts accepted to break even, so I do not expect either floor to get over the base.

### Step 15, result (2026-11-28 22:29–22:58, `results/spec_window_20261128_222948.json`)

| arm | gen tok/s | against base16 | DFlash at the same setting | drafted / accepted | accepted by position | expert loads |
|---|---|---|---|---|---|---|
| **base16** (this window) | **2.502** | — | | — | | 120,692 |
| Qwen3-0.6B, 1 drafted token, on the second card | 2.120 | **−15.3 %** | −10.9 % | 162 / 93 | 57 % | +21 % |
| the same, across both cards | 2.104 | −15.9 % | | 162 / 93 | 57 % | +21 % |
| up to 3 | 1.499 | −40.1 % | −22.1 % | 355 / 136 | 50 / 36 / 29 % | +63 % |
| up to 7 | 0.884 | −64.7 % | −43.9 % | 697 / 155 | 44 / 30 / 23 / 19 / 15 / 13 / 11 % | +164 % |
| 1 token, offered only at probability ≥ 0.90 | 2.398 | −4.1 % | | 84 / 76 | 90 % | +5 % |
| 1 token, offered only at probability ≥ 0.95 | 2.432 | −2.8 % | | 58 / 55 | 95 % | +3 % |
| 1 token, verified one token a pass | 1.984 | −20.7 % | −16.2 % | 165 / 89 | 54 % | +20 % |

- **As registered: every arm is under the base, and under DFlash at the same setting.** One drafted token is −15.3 % (−12 to −22 % expected). 57 % of its drafts are accepted, a little under the 60–72 % I expected and well under DFlash's 85 %. That is the gap between a 0.6B model guessing from the text and a drafter that reads the target's hidden states.
- **Where it sits does not matter.** On one card a draft step is 3.4 ms, across both 5.1 ms, of an 800 ms pass: −15.3 % and −15.9 %.
- **Longer drafts are much worse:** at seven the target loads 2.6 times the experts of the base (+164 %) to keep 155 of 697 drafted tokens, and runs at a third of the base's speed.
- **A probability floor gets close to the base and not over it.** Offering a draft only when the drafter is 95 % sure, 55 of 58 are accepted, and the run is still 2.8 % under: it now offers a draft in 58 of 199 passes, and those are the two-token passes that return at most 2.7 %.
- Verified one token a pass the text is the base's to the last character, as with DFlash.

**Steps 14 and 15 together:** no drafter pays on the streamed model, whatever it is and wherever it runs. The order is no drafter (2.50), an independent one held to its surest guesses (2.43), DFlash at one token (2.23), the independent one at one token (2.12), and every longer draft below that.

## Step 16: lower-level levers (2026-11-28, towards midnight)

The operator (2026-11-28): "Are there any lower level optimizations in llama.cpp or its build that mighr feasibly gain more speed?" What I looked at, and what it turned up before any run:

- **The CPUs' idle states.** `intel_idle` offers C1 (1 µs to leave), C2 (127 µs) and C3 (1,048 µs, the firmware's worst case). During a streamed run the 32 CPUs enter C2 and C3 60,000 times a second and stay 0.25 and 0.5 ms each time (the kernel's own counters, `results/cstate_20261128/idle_stats.py` and `ab.log`): the loader's threads sleep and wake many times inside every 5 ms layer. The main thread sleeps for the layer's loads, the I/O workers sleep between layers, the upload helpers between weights, and each wake-up waits for a CPU to come back.
  - A first, root-free test was not valid and is recorded as such: an idle-priority spinner on every CPU (`keepawake.c`) kept all 32 out of their idle states and HALVED the speed (2.556 → 1.325 tok/s) with every core still at full frequency and 53 °C. Anything in the pipeline that yields the CPU while it spins hands it to a spinner for a scheduler tick.
  - `patch_spin_wait.py` instead makes the loader's own waits spin before they sleep (`LLAMA_MOE_STREAM_SPIN_US` for the main thread and the I/O workers, `GGML_META_PARALLEL_SET_SPIN_US` for the upload helpers). Gate: OLMoE's text and misses unchanged with it on (`results/gate_20261128_spin/`).
- **The two cards' exchange.** Under tensor split every layer combines partial results across the cards. The run logs say: "NCCL not compiled in; falling back to internal AllReduce. Recompile with -DGGML_CUDA_NCCL=ON for best multi-GPU performance." Direct card-to-card access is also off unless `GGML_CUDA_P2P` is set or NCCL is compiled in, although the NVLink bridge is up (4 links at 14 GB/s). NCCL 2.21.5 is on disk in the training environment's `nvidia-nccl-cu12`.
- **Not levers:** the split decision uses regular expressions, but it is cached per tensor; CUDA already spin-waits on a machine with more CPUs than contexts; the token embedding is already on the host.

**Registered 2026-11-28 23:33, before the window.** The base is step 13's best (2.543–2.556 tok/s; a token is 391 ms: 69 × 5.3 ms of stall plus ~27 ms outside it). The link time for a layer's 100 MB is about 4.1 ms, so about 1.2 ms a layer is neither reading nor uploading.
- Spinning the main thread and the I/O workers: I expect **+3 to +12 %**; with the upload helpers spinning too, a little more.
- `GGML_CUDA_P2P=1`: **0 to +3 %**. It can only touch the ~27 ms a token outside the stall.
- One CPU thread instead of eight (`-t 1`; the only CPU op is the remap): 0 to +1 %.
- An NCCL build follows in its own window: 0 to +3 %, for the same reason as P2P.
- More than 1 % over the base counts as paying. Texts and misses as always.

### Step 16, result (2026-11-28 23:33 – 2026-11-29 00:00, `results/stripe_window_20261128_233315.json`, `stripe_window_20261128_235236.json`, `stripe_window_20261128_235735.json`)

| lever | gen tok/s | against the base | stall a layer-token |
|---|---|---|---|
| the base (step 13's best) | 2.559 | — | 5.29 ms |
| the main thread and the I/O workers spin instead of sleeping | 2.568 | +0.3 % | 5.29 ms |
| and the upload helpers, 0.5 ms | 2.568 | +0.3 % | 5.28 ms |
| and the upload helpers, 3 ms | 2.568 | +0.4 % | 5.28 ms |
| direct card-to-card access (`GGML_CUDA_P2P=1`) | 2.559 | 0.0 % | 5.29 ms |
| one CPU thread (`-t 1`) | 2.558 | 0.0 % | 5.29 ms |
| built with NCCL | 2.575 | (+0.6 %) | 5.24 ms |
| the base again, NCCL taken back out | 2.535 | −0.9 % | 5.32 ms |

Every text is October's with 117,956 misses, except the NCCL build's.

- **None of them pays** by the registered mark of 1 %. A rebuild alone moves the base by up to 1 % (the last row), which is more than any lever here.
- **Spinning: +0.3 %, not the +3 to +12 % I expected.** The CPUs do drop into deep idle states 60,000 times a second, but the wake-ups that cost anything are not on a token's path. The stall did not move.
- **NCCL changes the output.** It sums the two cards' partial results in another order, so the text leaves October's after 210 of 622 characters and the routing with it (117,780 misses). Its 0.6 % is therefore not a like-for-like gain, and the build is back without it. The internal AllReduce stays, with the text every step here is checked against.
- **Why nothing low-level is left, read from step 13's cache sweep:** the stall falls in a straight line with the share of loads served from RAM (7.26, 6.50, 5.83 and 5.38 ms at 0, 15.6, 32.3 and 45.0 %), 0.042 ms a point. That is the drives' rate for what is read and the links' rate for everything: hardware time, which no waiting strategy or library changes.

**Not run, and why.**
- The cards' PCIe maximum payload size: if the links run at 128-byte payloads, 256 would carry a few per cent more. Reading it needs root (`sudo lspci -vv`), and changing it is a kernel parameter or a firmware setting. *(Closed 2026-11-29: the operator read it and it is already 256, the most the ports allow; see "the cards' links" below.)*
- A profile of where the remaining ~25 ms a token outside the stall goes: `perf` is installed, but `kernel.perf_event_paranoid` is 4, so it needs root. To lift it until the next boot: `sudo sysctl kernel.perf_event_paranoid=0 kernel.kptr_restrict=0` (the second makes kernel symbols readable); back with `=4` and `=1`.
- Sending a load's six copies with one synchronize instead of six: at most the tail after a layer's last read, a per cent or two.
- Compiler flags, LTO or profile-guided builds: the time is in waits on the drives and the cards, not in compiled code.

The build keeps `patch_spin_wait.py` (off unless its switches are set) and is configured without NCCL.

### Step 16, the cards' links: the operator's `lspci` output, and a check registered 2026-11-29 08:49 before its run

The operator ran `sudo lspci -vv` and saved the payload lines (`~/maxpay.txt`, 2026-11-29 08:43). Read with the link speeds the kernel shows without root (`/sys/bus/pci/devices/*/current_link_speed`):

| device | port | payload in use | the most the device and its port allow | link |
|---|---|---|---|---|
| card 0 (`01:00.0`) | CPU, `00:01.0` | 256 bytes | 256 | 16 GT/s x8 |
| card 1 (`02:00.0`) | CPU, `00:01.1` | 256 bytes | 256 | 16 GT/s x8 capable; **2.5 GT/s x8 while idle** |
| first 4 TB drive (`03:00.0`) | CPU, `00:06.0` | 256 bytes | 256 (the drive 512, the port 256) | 16 GT/s x4 |
| the two chipset drives (`04:00.0`, `05:00.0`) | chipset, `00:1a.0` / `00:1b.0` | 256 bytes | 256 (the drives 512, the ports 256) | 16 GT/s x4 |

- **The payload size is not a lever.** Every link on a token's path already runs the largest payload its root port supports. The item in "Not run" above is closed.
- **Seen on the way:** card 1's link sits at 2.5 GT/s when the card is idle (the driver's power saving; `nvidia-smi` shows generation 1 of 4 and state P8). Card 0 holds the desktop and sits at 16 GT/s. In a streamed run the cards compute for a few milliseconds a layer and wait the rest, so the question is whether the driver ever drops a link during a run.

**The check.** `link_sampler.py` reads both cards' link speed about 200 times a second beside one run of the best configuration (`stripe@dchunk=1@chunk=128@pup=1@ram=96@slots=17`, 256 tokens).

Registered:
- I expect **both links at 16 GT/s for at least 99 % of the generation's samples** (about 85 % sure). A load's upload measures 0.95 ms for about 10 MB a card, 10.5 GB/s, which 8 GT/s x8 cannot carry (7.9 GB/s), so the links are at full speed for most uploads at least.
- A link under 16 GT/s for more than 1 % of the generation would be a lever (keep the card at its top performance level), sized by the share.
- The run itself should land within 1 % of 2.535–2.559 tok/s with October's text and 117,956 misses; otherwise the sampler disturbed it and the reading is void.

### Step 16, the cards' links: result (2026-11-29 08:49–08:56, `results/link_20261129_084937.json`, `stripe_window_20261129_084940.json`, `stripe_window_20261129_085306.json`)

| run | gen tok/s | a token | stall a layer-token | per load: read / upload |
|---|---|---|---|---|
| last night's base (step 16, after the rebuild) | 2.535 | 394.52 ms | 5.320 ms | 1.853 / 2.156 ms |
| this morning, the sampler beside it | 2.460 | 406.48 ms | 5.45 ms | 1.86 / 2.24 ms |
| this morning, no sampler (the control, straight after) | 2.458 | 406.79 ms | 5.460 ms | 1.864 / 2.251 ms |

Both texts October's, 117,956 misses, 44.46 % of loads from the RAM cache, as last night.

- **Both links hold 16 GT/s through the whole run.** 36,154 samples at 195 a second. Card 0 never left 16 GT/s. Card 1 rose from 2.5 to 16 GT/s 0.35 s after the run started, stayed there for all 103.5 s of generation without one change, and fell back 1.6 s after the process ended (5 GT/s, then 2.5 GT/s 1.8 s later). The expectation held; the link speed is not a lever.
- **The registered band was missed, and not by the sampler.** The sampled run was 3.0 % under last night's base, outside the 1 % I registered as the sign of a disturbed run. The control without the sampler is the same to 0.08 % (406.79 against 406.48 ms a token), so the sampler does not disturb and the link reading stands. I registered the band as a test of the sampler and it turned out to test the morning instead.
- **The base is 3 % lower this morning (read after the fact, cause not tested).** The loss is on the upload side: 2.156 → 2.251 ms a load (+4.4 %), reads level (+0.6 %). Card 0 carries a remote-desktop session this morning: RustDesk's connection manager started at 08:42, seven minutes before the run (RustDesk 318 MiB and `gnome-remote-desktop` 260 MiB on the card; 1,053 MiB in use against 697 last night, 111 W at 2 % utilisation). That is a candidate and no more: I did not close the operator's session to test it. It is one more reason to compare arms only inside one window. **Withdrawn the same morning.** The operator: "It is not likely rustdesk as I usually remote into this machine to work and it has been running this whole time through Olmo and Mimo work." The runs' own logs agree: on 2026-11-28 at 20:37 the encoder on card 0 was at 6–8 % with the same traffic as this morning (`pcie_dmon.txt` of `mimo_measure_20261128_203658_*`) and that run was 2.543 tok/s; the runs at 23:33–23:52 with the encoder idle were 2.556–2.575. A session costs 1 % at the most, so this morning's 3 % has no known cause.

## Step 17: a profile of the host side (2026-11-29 morning; the operator lifted the block on `perf`)

The operator set `kernel.perf_event_paranoid=0` and `kernel.kptr_restrict=0` (until the next boot). One run of the best configuration with three recordings beside it (`perf_profile.py`, `results/perf_20261129_091105/perf_window.sh`):
- every CPU's on-CPU samples for the whole run (cycles, 499 a second, kernel call chains);
- for 15 s of the generation, every context switch of every thread of `llama-completion` with the kernel stack it blocked in and the time it came back: off-CPU time by reason;
- for the same 15 s, the main thread's on-CPU samples with full call chains;
- each thread's CPU time from the scheduler's counters and the size of the output, once a second.

Found while setting up, before any run: both cards are behind the IOMMU in translated mode (their groups' type is `DMA-FQ`; the kernel command line sets nothing about it), and the loader's 96 GiB cache is `cudaMallocHost` memory. What the translation costs the cards' own transfers cannot be seen from the host; what it costs the CPUs can.

**Registered 2026-11-29 09:11, before the run.** A token this morning is 406.5–406.8 ms: 69 × 5.46 ms of stall (377 ms) and about 30 ms outside it.
- **E1, the claim step 16 ended on** ("the time is in waits on the drives and the cards, not in compiled code"): on the main thread, llama.cpp's own code (the binary, `libllama`, the `libggml` libraries and the C++ runtime under them) is **under 20 ms a token (5 %)**; I expect 5–15 ms and am about 70 % sure of the mark. More than 20 ms would be a software lever and the call chains name it. The rest of the main thread's token is blocked (waiting for loads) or inside the NVIDIA libraries and driver.
- **E2:** the I/O workers and the readers spend under 10 % of their on-CPU time copying memory; their time off the CPU is in the drives' reads and in the NVIDIA driver.
- **E3:** the kernel's IOMMU work (map, unmap, flush queue) is **under 3 % of all on-CPU samples during generation** (about 60 % sure). Above that, a boot with the IOMMU in passthrough is worth the operator's reboot on the CPU side alone.
- **E4:** everything that is not `llama-completion` or the kernel working for it (the desktop, RustDesk, `gnome-remote-desktop`, VS Code and this session) takes under one CPU of the 32 during generation.
- **E5:** the profiled run is within 1.5 % of this morning's 406.5–406.8 ms a token with October's text and 117,956 misses; outside that, the recorders disturbed it and the times are read with that in mind.
- What a host profile cannot show: time on the cards themselves, and the links.

### Step 17, result (2026-11-29 09:11–09:14, `results/perf_20261129_091105/report.md`; the recordings, 600 MB, are in `~/tmp/moe_stripe/perf_20261129_091105/`)

The profiled run: 401.46 ms a token (2.491 tok/s), October's text, 117,956 misses, no lost events. That is 1.3 % FASTER than the two controls twenty minutes earlier (406.5–406.8), inside the registered band, so the recorders did not slow it (E5 holds) and the base moves by more than a per cent inside one morning.

**A token's 401 ms on the main thread** (its CPU time from the scheduler's counters, split by 681 samples with full call chains; its time off the CPU from every switch in a 15 s slice, 37 tokens):

| | ms a token | share |
|---|---|---|
| blocked, waiting for a layer's expert loads (the stall) | 366.7 | 91 % |
| inside the NVIDIA library, waiting for the cards to finish a layer (`ggml_backend_cuda_synchronize`) | 24.4 | 6.1 % |
| inside the NVIDIA library otherwise (sending the routing, the AllReduce 1.3 ms, starting the kernels) | 5.1 | 1.3 % |
| llama.cpp's own code | 6.0 | 1.5 % |

llama.cpp's own 6.0 ms: the remap operation 1.8, the two-card backend looking up where each tensor lives (`get_split_state`) 1.4, the check whether the CUDA graph must be rebuilt 0.7, the rest under 0.4 each (the sampler 0.25).

**The other threads during a token** (ms a token summed over the group; a token is 401 ms, so 32 threads have 12,847 ms):

| group | on the CPU | off the CPU |
|---|---|---|
| 32 readers | 235 ms (1.8 %): the kernel's direct-read path 185, IOMMU mapping 18 | 8,785 ms (68 %) inside a drive's read; 3,767 ms (29 %) idle, nothing queued |
| 16 upload threads (8 I/O workers and their 8 helpers) | 1,403 ms (22 %): all of it spinning in `libcuda` for a copy to a card to finish | 5,174 ms idle on a condition variable |

- On average 21.9 of the 32 readers are inside a drive read (30,400 reads of 128 KiB a token, 0.29 ms each), and 3.1 of the 16 upload threads are waiting on a copy.
- `llama-completion` uses 4.17 CPUs of the 32, 3.6 of them spinning in `libcuda` and reading the clock while a card works. Everything else on the machine uses 0.43 CPUs (VS Code 0.13, the desktop 0.08, `perf` itself 0.07, RustDesk and the screen capture about 0.08).

**Against the registration.**
- **E1 holds.** llama.cpp's own code on the main thread is 6.0 ms a token (1.5 %), under the 20 ms mark and inside the 5–15 ms I expected. Step 16's claim stands on a measurement now: compiler flags, LTO or a tidier graph walk have 6 ms to work on.
- **E2 holds.** Nothing copies memory: the readers' CPU time is the kernel pinning the pages and building the requests (`try_get_folio`, `gup_fast_pte_range`, `bio_split_io_at`), not copies, and it is 7.7 µs of CPU a read against 290 µs in the drive.
- **E3: missed as registered, held in the unit that means something.** I registered "under 3 % of on-CPU samples" and the count is 3.8 %. But a sample is not a slice of time here: in frequency mode a CPU that is busy a tenth of the time still gives 499 samples a second (my first table had `llama-completion` on 11.4 CPUs; the scheduler says 4.17). Weighted by cycles the IOMMU work is **1.5 % of the busy cycles, 28 ms of CPU a token** spread over 32 readers and the interrupt handlers. With 28 of 32 CPUs idle that CPU time buys nothing back, so the CPU side of the IOMMU is not a lever. What the translation costs inside the transfers themselves is still unseen from the host.
- **E4 holds:** 0.43 CPUs for everything else.

**What the profile says about the stall.** No software on the host is in the way: during the stall the main thread sleeps, the readers sit in the drives and the upload threads wait on the cards. But neither device works the whole time. The readers spend 68 % of a token inside a read and 29 % with nothing queued (a layer queues some 400 reads at once, so they are all busy or all idle); the drives deliver 9.5 GB/s over the token and about 14 GB/s while reads are queued. Each card's link carries 9.5 GB/s over the token, payload and framing (`pcie_dmon.txt`), which is 60 % of the 15.75 GB/s a PCIe 4.0 x8 link can carry; how that splits into idle time and a lower rate while a copy runs is not measured. The gaps are the pipeline's shape: a layer's loads cannot start until the layer before has been computed (0.35 ms on the cards, 0.16 ms on the host), and its last copy to the cards has to end after its last read. So the levers left on the host are three, none of them low-level tuning:
- **Read ahead of the routing.** The readers have nothing queued for 29 % of a token; reading the next layer's likely experts into the RAM cache during that time is exact (a wrong guess only wastes a read). Its size depends on how well a layer's experts can be guessed before the layer before it has run, which is not measured.
- **The links' rate while a copy runs,** two unseen things a root shell can test: the cards' maximum read request is the default 512 bytes (`setpci`, back at the next boot), and the IOMMU translates every transfer (one boot with `iommu.passthrough=1`). I cannot size either from here.
- **Fewer bytes:** more RAM for the cache, or a smaller model.

Not levers, by this measurement: the 24 ms a token the cards compute (6 %), llama.cpp's own 6 ms, the AllReduce's 1.3 ms, and anything about CPU time.

## Step 18: reading ahead of the routing (2026-11-29)

The operator (2026-11-29, after step 17's three levers): "Lift is retracted. Go ahead with 1." Lever 1 is to use the readers' idle time to read a layer's likely experts into the RAM cache before that layer's routing is known. It is exact: a wrong guess only wastes a read.

**What the numbers and the code already say, before any run.**
- A token makes 343 loads, 4.97 a layer: 44.5 % come from the RAM cache and 55.5 % from the drives (2.76 a layer). By step 13's cache sweep the stall falls 0.042 ms for each point of loads that needs no read, so one drive load a layer turned into a RAM hit is worth about 0.85 ms of the 5.4 ms stall.
- The readers have nothing queued for 29 % of a token (step 17), about 1.2 experts' worth of reading a layer.
- **Recency is used up.** The slots and the RAM cache already hold whatever was used in the last 27 tokens of loads, so a drive load is by construction an expert that was not used lately. A guess has to come from the token's own state. Candidates: (a) the next layer's router applied to this layer's router input (a "lookahead": one small matrix product in the graph, no new weights); (b) which experts followed which, counted as the run goes; (c) plain popularity.
- **A wrong guess must not evict a useful slab.** The cache's hits are proportional to its size, so guesses placed in the cache's own order would push recent slabs out (by my arithmetic they would lose below a precision of about 44 %). Guesses therefore need a small pool of their own (about 128 slots, 2.5 % of the cache, a point of hits) and move into the cache only when used.

**Phase A, measure before building.** `patch_log_routing.py` (`LLAMA_MOE_STREAM_LOG_ROUTING=<file>`) writes for every layer of every token: the experts chosen, where each one was (slot, RAM, drive), which of the layer's experts were cached, and the router's input. One 1,024-token run of the best configuration; `routing_predict.py` then scores each predictor offline: with m guesses a layer among the experts not cached, how many are drive loads of the next layer (precision) and what share of those loads they cover.

**Registered 2026-11-29 09:39, before the log exists.**
- The lookahead one layer ahead: its top 8 share 40–70 % with the true routing; on the drive loads its precision at one guess a layer is 30–60 %. I am about 50 % sure it reaches 40 %.
- The predictors that need only the log, (b) and (c): precision under 20 %.
- **The rule:** build the prefetcher if a predictor reaches a precision of 40 % at one guess a layer or more (sized: 1.2 guesses × 0.4 × 0.85 ms = 0.41 ms of the 5.4 ms stall, about +7 %); stop and report if the best is under 25 %; between the two I say what I would do and why.
- The logged run's text must equal step 13's 1,024-token text and its misses: the logging may not change the output.

### Step 18, phase A result (2026-11-29 09:41–09:50; `results/routing_20261129_n1024.json`, the log `~/tmp/moe_stripe/routing/n1024.bin`, 1.9 GB)

The logged run gave step 13's 1,024-token text to the character and its 379,763 misses, so the logging changes nothing (OLMoE on the CPU likewise, `results/gate_20261129_log_routing/`). Offline, the logged router inputs through the model's own router weights give back 613,117 of the 613,120 logged experts, so the replica is right. Scored on the 935 generated tokens (a layer then takes 3.17 experts from its slots, 2.29 from RAM and 2.54 from a drive):

| predictor of the next layer's drive loads | precision at 1 guess a layer | at 2 | at 3 | share of the drive loads covered at 1 / 2 / 3 |
|---|---|---|---|---|
| lookahead, one layer ahead | **64.2 %** | 54.8 % | 47.5 % | 25.5 / 43.4 / 56.5 % |
| lookahead, two layers ahead | 53.9 % | 45.2 % | 39.0 % | 21.5 / 36.1 / 46.7 % |
| lookahead, three layers ahead | 46.6 % | 38.7 % | 33.3 % | 18.7 / 31.1 / 40.1 % |
| which experts followed which, counted as the run goes | 31.2 % | 27.7 % | 25.2 % | 12.4 / 22.0 / 29.9 % |
| popularity | 6.1 % | 5.7 % | 5.4 % | 2.4 / 4.5 / 6.4 % |
| chance | 0.8 % | | | |
| a perfect predictor (a layer does not always have that many drive loads) | 83.9 % | 73.3 % | 63.3 % | 33.3 / 58.1 / 75.3 % |

- **The lookahead works.** The next layer's router applied to this layer's input names 73.9 % of the next layer's eight experts (63.2 % two layers ahead, 55.6 % three). Guessing every expert of its top 6 that is not cached is 1.97 guesses a layer, 69.7 % of them right, covering 54.4 % of the next layer's drive loads; its top 8 is 2.86 guesses at 61.5 %, covering 69.7 %. The precision is the same at every depth (64 % in each third of the layers).
- **Against the registration:** the overlap is just above the 40–70 % I expected and the precision at one guess above the 30–60 %. The counted followers reach 31 %, not the "under 20 %" I registered; popularity is useless as expected.
- **By the rule the prefetcher gets built:** 64 % at one guess a layer against the mark of 40 %.

### Step 18, phase B: the prefetcher (`patch_prefetch.py`, `LLAMA_MOE_STREAM_PREFETCH=<m>`)

- **Graph:** `build_moe_stream_hint()` adds the lookahead (the next layer's norm weights and router on this layer's FFN input, then a top-k) and `build_moe_ffn` hands its top 8 to the remap op as a second source. Wired into the MiMo and OLMoE builders.
- **Loader:** when a layer's routing arrives, the guesses for the next layer that are in neither the card's slots nor the RAM cache are queued, m at most. Four prefetch threads read them into RAM cache slots; their chunk reads are served only when no demand read is queued. A demand load that finds its expert being read ahead moves the rest of that read to the front of the demand queue and waits for it, so nothing is read twice. Nothing is uploaded early.
- **Cache:** a guess not yet used lives in a pool of 128 RAM slots that recycles its own oldest; a guess that comes true joins the cache proper.
- **Gate (CPU, OLMoE, 24 slots, `results/gate_20261129_prefetch/`):** the text and the 3,296 misses are the same with the read-ahead off, at 2 guesses a layer and at 4 (O_DIRECT) and at 2 buffered; unset, the graph and the loader are as before. At 2 guesses 2,004 were read and 1,599 used (79.8 %), the RAM cache's hits went from 4 % to 44 % of loads and the O_DIRECT stall from 1.77 to 1.24 ms a call; at 4 guesses the stall was back at 1.81 ms (half the guesses wrong, 1,933 loads waiting on a read-ahead still in flight).
- `measure_mimo.py --prefetch` and `stripe_window.py` `pf=`, `pftop=`, `pfpool=`, `pfread=`.

**Registered 2026-11-29 09:56, before the window.** Arms, each cold, on the best configuration: the base, 1, 2 and 3 guesses a layer, 2 guesses with the guesses' reads capped at 16 of the 32 readers, and the base again.
- Every text October's and 117,956 misses in every arm.
- The RAM cache's share of loads rises from 44.5 % by the guesses that came true: to about 57 % at one guess and about 65 % at two (phase A's precisions times the guesses queued).
- Speed: a guess does not remove a read, it moves it into the 29 % of a token the readers idle, about 1.2 experts' worth a layer. At two guesses I expect the stall down by 0.4 to 0.9 ms of the 5.4 and **generation +7 to +17 % (best guess +10 %)**; at one guess +4 to +10 %; three guesses no better than two.
- Paying means more than 2 % over the mean of the two base runs.
- If it does not pay, the likeliest reason: a guess's chunk read already in a reader holds that reader for 0.3 ms when the next layer's real reads arrive, and a load that joins a half-read guess still waits for its second half.

### Step 18, phase B result (2026-11-29 09:56–10:13, `results/stripe_window_20261129_095634.json`)

| arm | a token | gen tok/s | against the base | stall a layer-token | per load: read / upload | loads served from RAM | read from the drives | guesses read / used |
|---|---|---|---|---|---|---|---|---|
| base | 406.88 ms | 2.458 | | 5.46 ms | 1.86 / 2.25 ms | 44.5 % | 1,339 GB | |
| 1 guess a layer | 388.73 ms | 2.572 | **+4.7 %** | 5.13 ms | 1.34 / 2.69 ms | 58.0 % | 1,452 GB | 21,532 / 16,754 (77.8 %) |
| 2 guesses | 387.73 ms | **2.579** | **+5.0 %** | 5.12 ms | 1.19 / 2.71 ms | 67.3 % | 1,578 GB | 38,847 / 27,751 (71.4 %) |
| 3 guesses | 389.67 ms | 2.566 | +4.5 % | 5.18 ms | 1.10 / 2.54 ms | 73.1 % | 1,673 GB | 50,467 / 34,661 (68.7 %) |
| 2 guesses, their reads capped at 16 readers | 395.48 ms | 2.529 | +3.0 % | 5.22 ms | 1.26 / 2.57 ms | 67.2 % | 1,577 GB | 38,730 / 27,707 (71.5 %) |
| base again | 407.47 ms | 2.454 | | 5.47 ms | 1.86 / 2.26 ms | 44.5 % | 1,338 GB | |

Every text is October's with 117,956 misses. The percentages are against the two base runs' mean, 407.18 ms.

- **It pays, about 5 %,** by the registered mark of 2 %. One guess a layer gets nearly all of it; a third guess and a cap on the guesses' readers both cost.
- **Against the registration:** one guess is inside its range (+4 to +10 %); two guesses, +5.0 %, is under the +7 to +17 % I registered. The cache's share of loads moved as predicted (58 % and 67 % against 57 % and 65 %), and the guesses are better in the run than phase A scored them (78 % and 71 % used against 64 % and 55 %).
- **Why the speed did not follow the cache: the cards' links are the wall now.** The reads did get out of the way (read time a load 1.86 → 1.19 ms), but the upload time a load rose from 2.25 to 2.71 ms and the stall fell only 0.34 ms, where step 13's rule of 0.042 ms a point gave 0.96. That rule was measured where a load from RAM arrived alone; with two thirds of a layer's loads ready at once, their copies queue on the two links. A layer sends 100 MB to the cards; in 5.12 ms that is 9.8 GB/s a card for the whole stall, the rate one uncontended load reaches (10.5 GB/s, step 13). The drives are full as well with two guesses: 66 MB a layer including the wrong guesses, 12.9 GB/s.
- **So the next lever is the rate of a copy to a card,** step 17's second lever. An expert goes up as three copies of 3.3 MB a card, each launched and waited for separately; at 10.5 GB/s against a link that can carry 14, a copy seems to cost 50–80 µs beyond its bytes (not measured yet). In software: one wait a load instead of three, or fewer, larger copies. Under a root shell: the cards' maximum read request and the IOMMU.
- **The best configuration is now** `stripe@dchunk=1@chunk=128@pup=1@ram=96@slots=17@pf=2`. It reads 18 % more from the drives for its 5 %.

## Step 19: the rate of a copy to a card (2026-11-29)

The operator (2026-11-29): "Do you have thoughts on patterns that might reach closer to the 14GB/s limit?", then "Proceed". After step 18 the cards' links are the wall: a layer sends 100 MB and the stall is that at 9.8 GB/s a card.

**How a slab goes up today, read from the code.** `ggml_backend_meta_buffer_set_tensor` hands each card its half of a weight as one `ggml_backend_tensor_set_2d`, which is `cudaMemcpy2DAsync` (one row) followed at once by `cudaStreamSynchronize` on the calling thread's own stream (`ggml-cuda.cu`). So an expert is three copies of 3.34 MB a card, each launched and waited for before the next; card 0's on the I/O worker, card 1's on that worker's helper thread; up to eight workers at once.

**The patterns to try**, all moving the same bytes: (1) queue a load's copies and wait once, or once a layer; (2) one uploading thread a card; (3) the flat copy call in place of the 2D one; (4) the cache's memory on 2 MiB pages (step 17 saw the kernel pin it 4 KiB at a time, and the cards are behind a translating IOMMU); (5) fewer, larger copies, which needs another layout on the cards.

**First a benchmark without the model** (`upload_bench.cpp`, `upload_bench.py`): pinned host memory to both cards in expert-sized pieces, by pattern. It says what each pattern can reach before llama.cpp is touched.

**Registered 2026-11-29 10:42, before the benchmark exists.**
- Today's pattern, one thread a card, both cards at once: 10–10.8 GB/s a card (the 10.5 one uncontended load reaches in the runs). If the benchmark does not land there it is not measuring what the loader does.
- Copies queued with one wait at the end, one thread a card: **12 GB/s or more** (I am about 60 % sure); the earlier logs' best rate on these links is about 12.7.
- The flat call against the 2D one: no difference (70 % sure).
- More threads a card with today's pattern: no more in total than one thread with queued copies.
- 2 MiB pages under the host memory: 0 to +10 %; I give it 40 % to be worth more than 3 %.
- Both cards at once against one alone: within 5 % a card.

### Step 19, the benchmark's result (2026-11-29 10:44, `results/upload_bench_20261129_104459.json`; 4 GB a card a configuration, the median of three)

| pattern (3.34 MB pieces unless said) | card 0 | card 1 |
|---|---|---|
| today's: the 2D call, a wait after every copy, one thread a card | 11.04 GB/s | 11.81 GB/s |
| the flat call instead | 11.11 | 11.81 |
| a wait every 3 copies (once an expert) | 11.14 | 11.89 |
| a wait every 15 copies (once a layer) | 11.25 | 11.93 |
| one wait at the very end | 11.27 | 11.94 |
| today's with 2, 3, 4 or 8 threads a card | 11.16–11.21 | 11.88–11.93 |
| pieces of 0.26 / 1.05 / 10 / 50 / 200 MB, a wait after each | 9.40 / 10.66 / 11.23 / 11.27 / 11.29 | 10.03 / 11.41 / 11.94 / 11.99 / 12.00 |
| today's from memory on 2 MiB pages (all 4 GiB of it was) | 11.29 | 11.96 |
| one wait at the end, from 2 MiB pages | 11.48 | 12.08 |

Both cards at once; a card alone is within 1 % of the same figure.

- **No pattern gets near 14 GB/s. The links carry 11.3 GB/s (card 0, which also holds the desktop) and 12.0 GB/s (card 1) whatever the pattern,** and today's pattern already reaches 98 % of that. A copy costs about 6 µs beyond its bytes (the rate by piece size), not the 50–80 µs I supposed in step 18.
- **Against the registration:** today's pattern lands at 11.0 / 11.8, above the 10–10.8 I expected (the loader's 10.5 has its own gaps in it). Queued copies do NOT reach 12 on card 0 (11.3) and barely miss it on card 1: my 60 % was wrong, the gain from queueing is 1–2 %. The flat call makes no difference, more threads make none, the two cards do not disturb each other: as registered. Pages of 2 MiB give 1.3–2.2 %, under the 3 % I gave 40 % to.
- **So none of the patterns is worth building:** the best of them together (one wait a layer, 2 MiB pages) would raise the links' rate by about 4 %, and the run does not use the rate they already have.
- **What it says about the run, and a correction to step 18.** In the run a card receives 9.8 GB/s over the stall, 86 % of what its link carries with this very pattern. The missing 14 % is the link waiting for bytes, not the way they are copied. Step 18 called the links "the wall"; that was too strong. With two guesses a layer the DRIVES are the fuller of the two: 66 MB a layer including the wrong guesses, 12.9 GB/s, against about 14 with every reader busy. And a load that waits for a guess still being read is not counted in the loader's read time, which is why the read time a load fell while the stall barely did: 43 % of the guesses used were still in flight when asked for.
- The gap between 12 and 14 GB/s lies under the software: the cards ask for memory in requests of 512 bytes and every one is translated by the IOMMU. Only the two root tests of step 17 reach it.

### Step 19, follow-up window: the read-ahead's waste and the readers. Registered 2026-11-29 10:47, before it runs

If the drives are the fuller side, two knobs that need no code should move the speed: guessing only from the lookahead's top 4 or 6 (fewer wrong guesses: phase A has 77 % and 70 % right there against 62 % in the top 8), and more readers (the 32 readers set the drives' queue depth, and with the read-ahead they are never idle; 48 readers lost 1 % in step 13, when they idled 29 % of the time). Arms on two guesses a layer: the top 8 as it is (twice), the top 4, the top 6, 48 readers, 64 readers.
- Top 4 or top 6: 0 to +2 % over the top 8.
- 48 or 64 readers: 0 to +4 %; I am not sure of the sign.
- More than 1.5 % over the mean of the two top-8 runs counts as paying. Every text October's with 117,956 misses.

### Step 19, result of the follow-up window (2026-11-29 10:47–11:04, `results/stripe_window_20261129_104702.json`)

| two guesses a layer, and | a token | against the top 8 | read from the drives | guesses read / used |
|---|---|---|---|---|
| from the lookahead's top 8 (twice) | 387.87 · 388.06 ms | | 1,578 GB | 38,835 / 27,743 (71.4 %) |
| from its top 4 | 388.15 ms | −0.0 % | 1,416 GB | 23,746 / 20,749 (87.4 %) |
| from its top 6 | 387.08 ms | +0.2 % | 1,498 GB | 32,550 / 25,468 (78.2 %) |
| 48 readers | 389.01 ms | −0.3 % | 1,578 GB | |
| 64 readers | 391.69 ms | −1.0 % | 1,578 GB | |

Every text October's, 117,956 misses. **Neither knob moves the speed, and that refutes what I wrote two sections up:** the top-4 arm reads 10 % less from the drives and is not a millisecond faster, so the drives are not the fuller side. Nothing pays by the 1.5 % mark. The stall is 5.11–5.12 ms in every arm.

**Two checks without the model** (`upload_bench` again, 30 GB a card; `results/upload_bench_20261129_readload/`): with 32 threads reading the stripe at 15.7 GB/s beside it, the copies run at 11.10 / 11.73 GB/s against 11.13 / 11.81 alone, so the drives and the links do not get in each other's way; and the stripe gives 15.7 GB/s to 32 readers and 17.0 to 64 in 128 KiB reads, well above the 12.9 the run asks of it.

**The stall, split** (`patch_stall_split.py`: counters in the loader, one more line in its statistics; `results/stripe_window_20261129_110746.json`, both texts October's):

| | stall a layer | before the first copy | with a copy to the cards in flight | between copies | after the last |
|---|---|---|---|---|---|
| base | 5.459 ms | 0.093 ms | 4.734 ms at 21.13 GB/s (both cards) | 0.628 ms | 0.004 ms |
| two guesses a layer | 5.113 ms | 0.064 ms | 4.702 ms at 21.27 GB/s | 0.343 ms | 0.004 ms |

- **The copies take 4.7 ms a layer in both, and that is the floor the stall sits on.** The read-ahead's whole gain is the gaps between copies, 0.63 → 0.34 ms. Step 18's reading was right: the cards' links set the pace.
- While a copy is in flight the two cards together receive 21.3 GB/s. The benchmark's rates for this pattern are 11.04 and 11.81; but a weight's two halves are sent together and the next weight waits for both, so the faster card idles behind the slower: twice 11.04 is 22.1 GB/s, and the run is at 96 % of that.
- **What is left above the floor, by these numbers:** the gaps (0.34 + 0.06 ms, 8 % of the stall); the coupling of the two cards (3.4 % of the copy time); one wait a load in place of one a copy (1–2 %); 2 MiB pages (1–2 %). And under the software, the links' own rate.

### Step 19, the build: each card's copies queued, one wait a load (`patch_deferred_upload.py`, `LLAMA_MOE_STREAM_DEFER_SYNC=1`)

The I/O worker launches a weight's copy to each card without waiting (`cudaMemcpy2DAsync` on its own stream on that card), goes on to the next weight, and waits once for both cards when the load's last copy is launched. No helper threads; each card works through its own queue, so neither waits for the other.

**Registered 2026-11-29 11:14, before the build.** Against two guesses a layer (387.9 ms a token, the copies 4.70 ms a layer at 21.3 GB/s):
- The copy time a layer falls to 4.40–4.55 ms (22.0–22.7 GB/s) and the gaps do not grow.
- **Generation +3 to +6 %** (366–377 ms a token). Paying means more than 2 %.
- Every text October's with 117,956 misses, or the arm is void.
- If it does not pay, the likeliest reason: the cards interleave the queued copies of several loads, so each load's last byte arrives later even though the link is never idle, and the stall is the wait for the last load.

### Step 19, result of the build (2026-11-29 11:17–11:32, `results/stripe_window_20261129_111735.json`; gates `results/gate_20261129_stall_split/`, `results/gate_20261129_defer/`)

| two guesses a layer, and | a token | against the reference | stall a layer | of it with a copy in flight |
|---|---|---|---|---|
| a wait after every copy, both cards side by side (the reference, twice) | 389.71 · 388.39 ms | | 5.104 · 5.120 ms | 4.71 ms at 21.3 GB/s |
| **copies queued, one wait a load** (no helper threads) | 387.89 ms | **+0.3 %** | 5.130 ms | 4.90 ms* |
| queued on card 0, the helper still waiting on card 1 | 388.52 ms | +0.1 % | 5.118 ms | 4.92 ms* |
| a wait after every copy, one card after the other (step 13's lever 1 off) | 400.20 ms | −2.8 % | 5.286 ms | 5.25 ms at 19.1 GB/s |

Every text October's with 117,956 misses. *With queued copies the count runs from a load's first launch to its one wait, so it includes the load's waits for its reads and is not the same measure.

- **It does not pay: +0.3 % against the +3 to +6 % I registered.** The stall did not move (5.13 against 5.11 ms). The patch stays in the build, off; the best configuration keeps `pup=1` and no `defer`.
- **Why, read after the fact:** letting each card work through its own queue can only speed the faster card, and the stall is the slower one. Card 0 takes 11.04 GB/s in the benchmark and card 1 11.81; card 0's half of a layer, 49.9 MB, is 4.52 ms at that rate whatever card 1 does. I registered the gain without asking which card the stall waits for.
- Step 13's lever 1 is still worth what it was: without it the run is 2.8 % slower.

### Step 19: where it stands

- **The operator's question, answered by measurement:** no copy pattern reaches 14 GB/s. These links carry 11.3 GB/s (card 0) and 12.0 GB/s (card 1) from pinned memory in any pattern; the loader's pattern was already at 98 % of that, and the one pattern change worth trying was built and is level.
- **The floor and the gap.** A layer's stall cannot be shorter than card 0's 4.52 ms. It is 5.11 ms. Three guesses of mine about the 0.6 ms between them were each tested and each wrong: a fixed cost a copy (6 µs, not 50–80), the drives being full of wrong guesses (reading 10 % less changes nothing; they give 15.7 GB/s and are asked for 12.9), and the two cards waiting for each other.
- **What I have not looked at:** when, inside a layer, card 0's link has nothing to send. The loader's counters cannot say; a trace of every read and copy of a few hundred layers would.
- **Under the software:** card 0's link is 6.5 % slower than card 1's, and it is the card that holds the desktop; whether that is the desktop or the slot is not known. Both links stop at 12 GB/s where the wire could carry 14: the cards' 512-byte read requests and the IOMMU are the two untested suspects, both needing root.
- Tools added: `upload_bench.cpp` / `upload_bench.py` (the copy benchmark), `patch_stall_split.py` (the stall's split in the loader's statistics, always on), `patch_deferred_upload.py` (`LLAMA_MOE_STREAM_DEFER_SYNC=1`; `stripe_window.py` `defer=1` with `pup=0`).

## Step 20: a restart for the last open levers (2026-11-29)

The operator (2026-11-29): "Can you prep the machine for restart so that we can test the last open levers?" The levers are the two under the software from steps 17 and 19, both about how fast a card reads host memory (11.3 / 12.0 GB/s where the wire could carry 14), and the question of card 0:
- the cards' maximum read request, 512 bytes (the PCIe default) → 4096: `setpci`, root, any time;
- the IOMMU translating every transfer (`DMA-FQ`) → passed through: a kernel parameter, so a restart;
- card 0's link 6.5 % slower than card 1's: the desktop, or the slot? The benchmark with the display manager stopped says which.

**What a restart touches, checked without root.**
- The next boot runs the same kernel (7.0.0-44, the newest installed) with the NVIDIA module built for it (595.99.02); nothing waits for a restart (`/var/run/reboot-required` absent); Secure Boot is off.
- The three-member array has never been through a boot. Its UUID in the kernel (13dac2a4-…) is the one in `/etc/mdadm/mdadm.conf`, the initramfs was rebuilt after that line was written (2026-11-28 17:57), and `/etc/fstab` mounts `/mnt/stream`, `/mnt/rockolmo` and `/mnt/rockolmo2` by filesystem UUID with `nofail` and a 10 s device timeout, so a slow or failed assembly cannot hold the boot.
- Nothing is running that a restart would hurt: no mission, no LLMVP, no training, no containers, no terminal multiplexer. `/tmp` is in RAM: its 300 KB (this session's scratch files) are copied to `~/tmp/claude_tmp_rescue_2026-11-29/`. The repository is committed and the fleet copy level.
- **Remote access does not come back by itself:** no automatic login in `/etc/gdm3/custom.conf`, RustDesk (a Flatpak) is not among the autostart entries, `ssh` is inactive. Somebody logs in at the machine after the restart.
- `kernel.perf_event_paranoid` and `kptr_restrict` both read 0 at the moment; the restart puts them back to 4 and 1.

**Scripts** (`dev/moe_stream/reboot/`, the operator's checklist in its `README.md`): `10_mrrs.sh show|4096|512` (root), `20_iommu.sh show|on|off` (root; one file under `/etc/default/grub.d/` and `update-grub`), `30_after_boot.sh` (no root: kernel, command line, IOMMU group types, array, mounts, the model's files, the build), `40_headless_bench.sh` (root, optional, from a text console before the desktop login: the benchmark with the display manager stopped, at both request sizes). The two without root were dry-run today.

**The baselines of this boot** (IOMMU translating, 512-byte requests, the desktop on card 0): the copy benchmark 11.04 / 11.81 GB/s in the loader's pattern, 11.27 / 11.94 queued, 11.29 / 11.96 from 2 MiB pages; the best configuration (`…@pup=1@ram=96@slots=17@pf=2`) 388.4–389.7 ms a token on this build, stall 5.11 ms a layer of which 4.70 ms with a copy in flight at 21.3 GB/s; without the read-ahead 406.8 ms.

**Registered 2026-11-29 11:49, before any of it.**
- The array assembles and mounts by itself after the restart: about 85 % sure. If not, `sudo mount /mnt/stream` after `cat /proc/mdstat`.
- Read requests of 4096 bytes, in the benchmark: within 1 % of 512 (65 %); a gain of more than 2 % (25 %).
- The IOMMU passed through, in the benchmark: 0 to +3 % (the 2 MiB pages, which spare it most of its work, gave 1.3–2.2 %); more than 3 % I give 30 %.
- With the display manager stopped card 0 reaches card 1's rate (11.8 GB/s): 60 %. Otherwise it is the slot or the link.
- The model follows the benchmark in part only: a gain of x % in the links' rate lowers the 4.52 ms floor by x %, and the stall is 0.6 ms above the floor for reasons not found. More than 1.5 % over the same boot's reference counts as paying; a restart alone may move the base by a per cent or two (it moved 3 % between yesterday evening and this morning without one).
- Every text October's with 117,956 misses.

### Step 20, before the restart: read requests of 4096 bytes (2026-11-29 11:57, `results/upload_bench_20261129_115732.json`)

The operator ran `10_mrrs.sh 4096` (both cards: Device Control 0x593f, maximum read request 4096 bytes) and `20_iommu.sh on` (`grub.cfg` carries `iommu.passthrough=1` on 4 kernel lines; the saved default entry is `gnulinux-simple-308ad6b5-…`). The benchmark again, the IOMMU still translating:

| pattern | 512 bytes (10:44) | 4096 bytes |
|---|---|---|
| the loader's (a wait after every copy) | 11.04 / 11.81 GB/s | 11.10 / 11.81 |
| queued, one wait at the end | 11.27 / 11.94 | 11.26 / 11.94 |
| pieces of 200 MB | 11.29 / 12.00 | 11.30 / 12.01 |
| the loader's, from 2 MiB pages | 11.29 / 11.96 | 11.20 / 11.96 |

- **The read request size is not a lever:** every figure is within 0.8 % of its 512-byte one, as registered (65 %). No model run followed.
- What the cards send upstream did not change either: card 1 sent 1,432 MB/s for 13,480 MB/s received during the benchmark (`results/upload_bench_20261129_mrrs4096/dmon_during_bench.txt`), 10.6 %, against 11.2 % in a model run at 512 bytes. Either the cards do not ask in larger requests when allowed to, or that traffic is not the requests.
- **Seen in the same counters:** card 1 receives 13.48 GB/s on the wire for 11.81 GB/s of data, 14 % of framing, and the wire's raw rate is 15.75 GB/s. So the link is 86 % full of packets while it delivers 75 % of its raw rate as data; with 256-byte payloads the framing would be about 8 %. The host seems to answer the cards' reads in packets smaller than the 256 bytes allowed (my reading of the ratio, not measured directly), and that, not anything the loader does, is most of the distance between 12 and 14 GB/s.
- The setting falls back to 512 at the restart.

### Step 20, after the restart (2026-11-29, up since 13:06): what came back, and the benchmark under passthrough

- **The restart.** The same kernel; `iommu.passthrough=1` on the command line and every card's and drive's IOMMU group of type `identity`; **the three-member array assembled and mounted by itself** (as registered), `/mnt/rockolmo`, `/mnt/rockolmo2` and `/home` too. The kernel's drive names moved again (the boot drive is `nvme0n1` now). `30_after_boot.sh` said NOT READY for two false reasons: it looked for the model and the build under `$HOME`, and it was run with `sudo`, where that is root's home. The script now uses the fixed path, and says READY. The optional headless benchmark was not run.
- **The copy benchmark** (`results/upload_bench_20261129_131006.json`, 13:10; 512-byte read requests again):

| pattern | translated (10:44) | passed through | card 0 / card 1 |
|---|---|---|---|
| the loader's (a wait after every copy) | 11.04 / 11.81 GB/s | **11.96 / 11.97** | +8.3 % / +1.4 % |
| queued, one wait at the end | 11.27 / 11.94 | 12.08 / 12.09 | +7.2 % / +1.3 % |
| pieces of 200 MB | 11.29 / 12.00 | 12.14 / 12.14 | +7.5 % / +1.2 % |
| the loader's, from 2 MiB pages | 11.29 / 11.96 | 11.96 / 11.97 | |

- **Passthrough is worth 1.2–1.4 % of the links' rate,** read on card 1, where nothing else changed; inside the registered 0 to +3 %. The 2 MiB pages now add nothing, which fits: they were sparing the IOMMU the same work.
- **Card 0 has caught up with card 1,** +7 to +8 %, and that is more than passthrough. The other thing that changed for card 0: no remote-desktop session was connected during this benchmark (card 0 holds 695 MiB and its encoder is idle), while this morning's benchmarks ran with one (1,065 MiB, and 430–450 MB/s leaving card 0 for the host even when idle: the screen being read back). So "the desktop or the slot" has a likely answer without the headless test, the remote session, but the two changes came together and it is not shown yet. The check is the 10-second benchmark with a RustDesk session connected.
- The operator's doubt of this morning (RustDesk runs through all the work) was about the 3 % between yesterday evening and this morning; this is another quantity, card 0's link rate, and the session's cost there was measured against a card without one.

**The model window. Registered 2026-11-29 13:11, before it runs:** the best configuration, the base without the read-ahead, the best again.
- Card 0's half of a layer now takes 4.17 ms (49.9 MB at 11.96 GB/s) where it took 4.52. If the stall keeps its 0.6 ms above that floor it falls from 5.11 to about 4.76 ms and a token from 389 to about 365 ms: **I expect 362–378 ms for the best configuration (+3 to +7.5 %)** and 385–398 ms for the base.
- More than 1.5 % over this morning's 388.4–389.7 ms counts as paying, with the caveat already registered that a restart alone can move the base.
- How much of any gain is passthrough and how much the missing remote session cannot be told from this window; the encoder's load during each run is in its `pcie_dmon.txt`.
- Every text October's with 117,956 misses.

### Step 20, result under passthrough (2026-11-29 13:11–13:27, `results/stripe_window_20261129_131132.json`, the 1,024-token run after it; a RustDesk session connected through all of it, as this morning)

| | this morning, translated | passed through | |
|---|---|---|---|
| the best configuration, a token | 388.4–389.7 ms (2.57 tok/s) | **342.73 · 342.23 ms (2.92 tok/s)** | **+13.6 %** |
| the same over a 1,024-token answer | 389.2 ms (2.57, last night) | **341.27 ms (2.93 tok/s)**, 349 s of generation | |
| the base without the read-ahead | 406.8 ms (2.46) | 351.77 ms (2.84) | +15.6 % |
| stall a layer (best) | 5.11 ms | 4.44 ms | |
| … with a copy in flight | 4.70 ms at 21.3 GB/s | 4.36 ms at 23.0 GB/s | |
| … gaps between copies, and before the first | 0.34 + 0.06 ms | 0.04 + 0.04 ms | |
| read time a load (best) | 1.19 ms | 0.65 ms | |
| the stripe alone, 128 KiB reads, 32 / 64 readers | 15.7 / 17.0 GB/s | 17.9 / 19.9 GB/s | +13.5 / +17 % |

Every text October's with 117,956 misses; the 1,024-token text is step 13's to the character with its 379,763 misses.

- **It pays, and far more than I registered** (342 ms against the 362–378 I expected). MiMo runs at 2.92 tok/s; a 1,000-token answer takes 5.7 minutes.
- **The gain is the drives, not the cards.** The links gained 1.3 % (card 1). The drives gained 13–17 % read alone, and in the run the read time a load halved and the gaps between copies closed. Under translation every 128 KiB read had its 32 pages mapped into the IOMMU for that one read, and the drive then wrote to addresses the IOMMU had not seen before. Step 17 saw the CPU's side of that, 1.5 % of the busy cycles, and I wrote that the IOMMU's CPU side was no lever and its device side unseen; the device side was the lever. (That the drive's writes were slowed by the translation is my reading of these numbers, not a measurement of it.)
- **The 0.6 ms of step 19 is found.** With a session connected card 0's link carries 11.54 GB/s, so its half of a layer is 4.32 ms; the stall is 4.44 ms, 0.12 above the floor where it was 0.6 above. The stall was waiting for bytes the drives delivered late, which none of my three guesses was.
- **The read-ahead is worth less now,** +2.7 % (351.8 → 342.5 ms) against +5 % under translation: with the drives quicker there is less idle time to use. It still reads 18 % more from the drives for it.
- **Card 0 and the remote session, settled in one boot** (`results/upload_bench_20261129_passthrough/`): with no session connected the two cards are equal, 11.97 / 11.97 GB/s; with a RustDesk session 11.54 / 11.95. The session costs card 0's link 3.6 % (the screen is read back off the card, 450 MB/s even when idle, and encoded there) and card 1 nothing. So it is not the slot, and the headless test is not needed. The stall waits for card 0, so a run with no session connected should be about 3 % faster than these; not measured, all four runs had one.
- **What a restart alone does is not separated here:** the model runs compare two boots. The benchmarks without the model put the gain on the drives, and a restart has not moved the base by more than 3 % before.
- **Where it stands:** the stall is at card 0's link. Left on this machine: no remote session during a run (about 3 %, by the benchmark), and fewer bytes. The links' framing (step 20, before the restart) is below anything set here.
- **Passthrough is in the boot configuration** (`/etc/default/grub.d/zz-moe-iommu-passthrough.cfg`) and stays until `20_iommu.sh off`. With it a device is not kept from reading or writing any memory; the kernel still translates for devices plugged in from outside (Thunderbolt). Keeping it is the operator's call.

## Step 21: NCCL again, now that the stall is at the links (2026-11-29 afternoon)

The operator (2026-11-29): "Can you see if NCCL stacks better on this setup even if the output will diverge a little?" Step 16 built the CUDA backend with NCCL for the two cards' per-layer AllReduce: +0.6 % (390.8 → 388.3 ms a token), and the text left October's after 210 of 622 characters because NCCL sums the cards' partial results in another order; the build went back. The operator now accepts the divergence.

- This time the NCCL build is a second build directory of the same sources (`~/build/moe_stream/llama.cpp/build-nccl`, the same options plus `-DGGML_CUDA_NCCL=ON` and NCCL 2.21.5 from the training environment), so the reference build is not touched and both run in one window. `measure_mimo.py --build-dir`, `stripe_window.py` `build=nccl`.
- What NCCL can touch: step 17 put the AllReduce at 1.3 ms of the main thread's token, inside the ~36 ms a token outside the stall. It does not touch the loads.

**Registered 2026-11-29 14:08, before the build.** Arms on the best configuration under passthrough, each cold: the reference, NCCL, NCCL, the reference.
- **Speed: +0.3 to +1.5 % for NCCL** (best guess +0.7 %: the 2.4 ms a token of step 16 on a 342 ms token). "Stacks better" would be more than 1.5 %.
- **Output:** the NCCL text leaves October's within the first few hundred characters, as in step 16, and its misses differ; the two NCCL runs give the same text as each other (I am about 80 % sure NCCL's order is fixed from run to run).
- One prompt cannot say whether the diverged answer is worse; I read both and say what I see, no more.

### Step 21, result (2026-11-29 14:09–14:20, `results/stripe_window_20261129_140952.json`)

| build | a token | gen tok/s | stall a layer | misses | text |
|---|---|---|---|---|---|
| the reference (internal AllReduce) | 341.67 · 342.06 ms | 2.927 · 2.923 | 4.43 ms | 117,956 | October's, all 622 characters |
| with NCCL | 341.39 · 341.27 ms | 2.929 · 2.930 | 4.42 ms | 117,780 | October's for the first 210 characters, then its own (584 in all); the same in both runs |

- **NCCL does not stack: +0.16 %** (341.33 against 341.87 ms), and the two reference runs are 0.39 ms apart from each other. It is under the +0.3 to +1.5 % I registered and far from the 1.5 % that "stacks better" needed. Step 16's 2.4 ms were mostly that window's noise between rebuilds; side by side from two build directories the difference is 0.5 ms a token.
- It could not have been much: the AllReduce is 1.3 ms of a 342 ms token on the host (step 17), and the stall, which NCCL does not touch, is 90 % of the token.
- NCCL was in use: the build's CUDA library calls `ncclAllReduce` and prints no fallback warning, and the routing and the text differ exactly as in step 16.
- **The output:** repeatable, as registered (both NCCL runs give the same text and the same 117,780 misses). It parts from the reference inside one sentence of the model's reasoning. One thing to see at that point: the reference calls the 282 cm⁻¹ band of calcite a lattice mode, which is the standard assignment, and the NCCL text calls it "ν2 (out-of-plane bend)", which it is not, before going on to list the same four bands. That is one sentence of one answer and says nothing about quality in general; it does show that "diverges a little" means a different chain of reasoning from the first flipped token on, not a small edit.
- **The build stays without NCCL.** The second build directory (`~/build/moe_stream/llama.cpp/build-nccl`, 1.5 GB) is left in place; removing it is the operator's call.

## Step 22: what is left without a smaller model or other hardware (2026-11-29 afternoon; offline, nothing registered)

The operator (2026-11-29): "Are there any other levers you can think of to try at all other than a smaller model/quant or hardware changes?" Where a token stands: 342 ms = 69 × 4.44 ms of stall, which is the layer's 100 MB going up the two links, plus 36 ms outside it (24 ms the cards computing, 6 ms llama.cpp's own code). So a lever has to send fewer bytes, use the tenth of a token the links idle, or shorten the 36 ms. Five candidates were sized offline from the routing log of step 18 and the model's files (no GPU run, exploratory):

- **Where the VRAM goes** (a run's own log): the KV cache is 475 MiB at a context of 8,192 (60 of the 70 layers attend over a 256-token window), so the context is no lever. 1.6 GB is free over both cards at 17 slots; a slot costs 1.38 GB.
- **The slot cache replayed** (`slot_sim.py`, `results/slot_sim_20261129_142904.json`; its copy of the loader's rule gives 372,041 misses where the run had 379,763, 2 % apart):

| slots a layer | the loader's rule | least recently used | the future known |
|---|---|---|---|
| 17 | 372,041 | +9.6 % | −16.8 % |
| 18 | −1.7 % | | |
| 20 | −4.7 % | | |
| 24 | −10.4 % | | |

  The same 1,173 slots split unevenly among the layers by greatest saving: −0.7 %. Early layers miss more (6.4 a token in the first third, 3.9 in the last) but gain no more from a slot.
- **Eviction rules that see the router's scores** (`slot_policy.py`, `results/slot_policy_20261129_143014.json`): a running mean of "was in the router's top k" or of the score itself, for every expert chosen or not, in 18 variants: all between 0.9 % and 4.2 % WORSE than the loader's rule. A rule that knew the future would save 17 %, and nothing I can compute from a token's own scores gets any of it.
- **Lossless compression of the expert weights** (18 slabs of three layers): the 4-bit codes carry 3.70–3.83 bits and the exponent byte of each block of 32 carries 0.6–1.6 bits of its 8, so an ideal coder needs 3.82 bits a weight where the file has 4.25: 10 % fewer bytes, about half of it from the exponents alone. `xz` gets 5.5 %. It would need a re-encoded copy on the drives and a decoder on the cards.
- **A router that leans towards the experts already loaded** (`cache_aware_sim.py`, `results/cache_aware_sim_20261129_143120.json`). NOT exact, and replayed open loop (a changed layer would change later scores, which this ignores). The lean is in units of the spread of a token's scores (1.04 logits on average):

| lean | loads | chosen experts not the router's own | router weight kept |
|---|---|---|---|
| 0.05 | −6.3 % | 4.1 % | 99.97 % |
| 0.1 | −12.7 % | 8.6 % | 99.88 % |
| 0.2 | −23.9 % | 16.1 % | 99.53 % |
| 0.35 | −37.1 % | 24.7 % | 98.70 % |
| 0.5 | −47.2 % | 31.4 % | 97.56 % |

  The router's eighth and ninth choices are often nearly tied, so many loads buy almost no routing weight. This is the one large lever left, and it changes the output; what it does to the answers is not known from this.

**Not sized here, by reasoning only:** uploading the next layer's guessed experts while the cards compute (the links idle about a tenth of a token; at most about half an expert a layer fits there, and a wrong guess evicts a slot); the 24 ms a token the cards compute (many small kernels and the two-card exchange; a GPU-side profile would say); llama.cpp's own 6 ms; no remote session during a run (+3.6 % on card 0's link, step 20); an 18th slot if a gigabyte can be found on each card.

## Step 23: the exact levers of step 22, built and measured (2026-11-29 afternoon)

The operator (2026-11-29): "Make the exactness changes and measurements first, then continue to the divergence option." The exact candidates of step 22 in order of cost, under passthrough, each against the best configuration (341.3–342.7 ms a token today) in its own window:

1. **An 18th slot** (`slots=18`): no code, if the memory is there.
2. **The cards' 24 ms a token.** No profile of the cards is at hand, so two switches the CUDA backend already has: `GGML_CUDA_DISABLE_GRAPHS` (are CUDA graphs carrying the many small kernels now?) and `GGML_CUDA_GRAPH_OPT=1` (its optional reordering onto concurrent streams).
3. **Upload-ahead** (to build): when a layer's loads are done and the cards start computing it, the links idle for about 0.4 ms. In that time the loader starts loading the likeliest guessed expert of the NEXT layer into one of that layer's slots, as a load issued early. If the guess is right the next layer finds it resident or under way; if wrong the slot holds an expert of no use, the first to be evicted.
4. **No remote session during a run:** not mine to switch; read off any run that happens to have none.
5. **Not built now, and why:** lossless coding of the weights (at most 10 % fewer bytes for a re-encoded copy of 500 GB and a decoder on the cards; the largest build here by far, so it waits for the operator's word after the others are in); llama.cpp's own 6 ms (under 1 % to win).

**Registered 2026-11-29 15:32, before the first window.**
- The 18th slot: I give it 40 % to fit at all (1.6 GB free over both cards, 1.38 GB needed, and the desktop's card is the tighter). If it runs: 1.7 % fewer loads and +1 to +2 %.
- CUDA graphs disabled: if they are in use now the run slows by 2–6 % (60 %); if nothing changes they are not in effect, and making them take is a candidate.
- `GGML_CUDA_GRAPH_OPT=1`: −1 to +2 %; if the text is not October's the arm is out of the exact list.
- Upload-ahead, one guess a layer: **+2 to +5 %**; paying means more than 1.5 %.
- No remote session: +2 to +3.5 %, from the benchmark.
- Every text October's with 117,956 misses (the 18-slot arm has its own count of misses).

### Step 23, results (2026-11-29 15:32–16:00; `results/stripe_window_20261129_153234.json`, `…_153559.json` (the arms after the failed one), `…_154658.json`; gate `results/gate_20261129_upload_ahead/`)

A RustDesk session was connected through all of it. Its load on card 0 moves the reference by itself: 337.3–337.5 ms a token in the two runs where the card's encoder averaged 4–5 %, 342.0–342.6 ms in the three where it averaged 7 %.

| lever | a token | against the reference | |
|---|---|---|---|
| an 18th slot | did not start | | card 0 ran out of memory by under 200 MiB (the KV buffer's allocation failed) |
| CUDA graphs disabled | 344.40 ms | −0.6 % | (reference in that window 342.20 · 342.57) |
| `GGML_CUDA_GRAPH_OPT=1` | 342.02 ms | +0.1 % | text October's |
| **upload-ahead, 1 guess from the lookahead's top 4** | **324.21 ms (3.08 tok/s)** | **+4.8 %** | 21,241 loads issued ahead, 90.4 % asked for |
| upload-ahead, 1 guess from its top 8 | 324.26 ms | +4.8 % | 23,332 issued, 88.0 % asked for |
| upload-ahead, 2 guesses from its top 8 | 334.26 ms | +1.7 % | 46,132 issued, 82.3 % asked for |
| (reference in the upload-ahead window) | 337.54 · 342.05 ms | | |

Every text is October's.

- **Upload-ahead pays, +4.8 %,** inside the registered +2 to +5 %. The three upload-ahead runs had the encoder at 7 %; against the reference run with the same load (342.05 ms) it is +5.5 %. The stall falls from 4.43 to 4.08 ms a layer. A second guess a layer takes most of it back: its copy is still on the links when the layer's real loads start.
- **Its cost:** a wrong guess gives up a slot, and now and then that slot's expert is asked for again: 118,383 misses against 117,956 (+0.4 %) at one guess, 119,255 (+1.1 %) at two. The routing is the model's own (the texts are identical); the count of misses is no longer its fingerprint when upload-ahead is on.
- **The 18th slot does not fit** while card 0 also carries the desktop and a remote session (I had given it 40 %). With no session it would have about 350 MiB more; not tried.
- **CUDA graphs are in use already** and worth 0.6 %; I had expected 2–6 % if they were. The optional reordering is level. Nothing found to shorten the cards' 24 ms a token without a profile of the cards.
- **No remote session:** not measured as such (one was always connected), but the reference's 1.3 % between an encoder at 4 % and at 7 % is the same effect in small.
- **Not built:** the lossless coding of the weights and llama.cpp's own 6 ms, for the reasons registered.
- **The best exact configuration is now** `stripe@dchunk=1@chunk=128@pup=1@ram=96@slots=17@pf=2@ua=1`: 3.08 tok/s.

## Step 24: the divergence option, a router that leans towards loaded experts (2026-11-29, late afternoon)

The operator's second half: "then continue to the divergence option." `patch_route_lean.py` (`LLAMA_MOE_STREAM_ROUTE_LEAN=<d>`, in logits; a token's scores spread about 1.04 logits): the choice of a layer's eight experts is made on score + d for every expert in the layer's slots and on the plain score for the others; the weights the chosen experts are mixed by stay the router's own. One input tensor carries the bonus for every (expert, layer), refilled before each decode from the slots as the previous token left them. **This is not exact:** other experts compute the token, so the output is not the model's.

Two measurements, on the best exact configuration (`…@pf=2@ua=1`, 324 ms a token):
- **speed and loads**, the usual 256-token window at d = 0.05, 0.1, 0.2 and 0.5;
- **how far the output moves**, with `llama-perplexity`'s comparison against the exact run's saved logits on the same text: the mean KL divergence a token, how often the top token is the same, and the perplexity (`lean_quality.py`).

**Registered 2026-11-29 16:01, before the patch is applied.** Step 22's replay was open loop; closed loop I expect its savings to within a third either way.
- Loads: −8 to −14 % at d = 0.1, −15 to −26 % at 0.2, −35 to −50 % at 0.5.
- Speed, a token being about 36 ms plus the loads: **+7 to +13 % at 0.1, +15 to +27 % at 0.2, +40 to +70 % at 0.5.** The read-ahead and the upload-ahead guess from the plain scores and will be right less often.
- The output: the same top token as the exact model on at least 97 % of positions at 0.1, 95 % at 0.2, and 88–95 % at 0.5; perplexity within 1 %, 2 % and 2–8 % of the exact run's. These are guesses; I have no measurement to anchor them.
- The 256-token answer will differ from October's at every d above 0.
- What is acceptable is the operator's to say; I report the trade.

### Step 24, results (2026-11-29 16:07–16:51; `results/stripe_window_20261129_160726.json`, `results/lean_quality_20261129_162031/`, `results/lean_quality_control_20261129_164517/`; gate `results/gate_20261129_route_lean/`)

**A first build did not run on the two cards.** MiMo has a selection bias for every expert (`exp_probs_b`, nearly constant within a layer), and my patch only leaned models without one, so the lean's input tensor was created and used by no layer; the two-card backend then refused to write it. The CPU gate had passed because OLMoE has no such bias. The patch now puts the bonus on the logit, before the gating function and before the model's bias, and the input skips its write if no layer took it.

**Speed, the 256-token answer** (the reference is the best exact configuration, `…@pf=2@ua=1`, 323.94 and 324.09 ms a token, text October's):

| lean d (logits) | a token | gen tok/s | against exact | loads | stall a layer | upload-ahead right |
|---|---|---|---|---|---|---|
| 0 (exact) | 324.0 ms | 3.09 | | 118,382 | 4.08 ms | 90.4 % |
| 0.05 | 300.47 ms | 3.33 | **+7.8 %** | −7.6 % | 3.73 ms | 89.7 % |
| 0.1 | 274.67 ms | 3.64 | **+18.0 %** | −16.2 % | 3.37 ms | 86.6 % |
| 0.2 | 245.12 ms | 4.08 | **+32.2 %** | −26.8 % | 2.95 ms | 84.8 % |
| 0.5 | 196.20 ms | 5.10 | **+65.1 %** | −43.9 % | 2.26 ms | 75.2 % |

**How far the output moves** (`llama-perplexity` against the exact run's saved logits; the head of wikitext-2's test set, 1,024 tokens read one a pass, 512 scored):

| lean d | perplexity | against exact | mean KL divergence a token | median | the same top token |
|---|---|---|---|---|---|
| 0 (exact) | 2.299 ± 0.178 | | | | |
| exact once more (the control) | | 1.0002 ± 0.0002 | 0.000000 | 0.000000 | 100.0 % |
| 0.05 | 2.269 | 0.987 ± 0.007 | 0.0098 ± 0.0013 | 0.0013 | 95.5 ± 0.9 % |
| 0.1 | 2.268 | 0.987 ± 0.007 | 0.0141 ± 0.0028 | 0.0020 | 95.7 ± 0.9 % |
| 0.2 | 2.274 | 0.990 ± 0.009 | 0.0175 ± 0.0023 | 0.0026 | 94.9 ± 1.0 % |
| 0.5 | 2.264 | 0.985 ± 0.009 | 0.0269 ± 0.0036 | 0.0042 | 94.5 ± 1.0 % |

- **The speed is more than registered at the small leans** (+18 % and +32 % against +7 to +13 % and +15 to +27 %) and as registered at 0.5 (+65 %). Closed loop the loads fall a little more than step 22's replay said (−16 % and −27 % against −13 % and −24 %), less at 0.5 (−44 % against −47 %).
- **The output moves, and by about the same amount at every lean.** The control shows the comparison has no noise of its own, so all of it is the lean. Already at 0.05 the top token differs from the exact model's on 4.5 % of positions, which is under the 97 % I registered for 0.1; from there to 0.5 it goes only from 95.5 to 94.5 %, above the 88–95 % I registered. The mean divergence grows 2.7-fold from 0.05 to 0.5 while the speed gain grows eightfold. The perplexity does not move at any lean (ratios 0.985–0.990, each within two of its own errors of 1, on the same text).
- **So the first step costs the most:** any lean flips some near-tied tokens, and a larger lean adds little to that. If a divergent run is acceptable at all, 0.2 or 0.5 is the better trade by these measures than 0.05.
- **What this does not measure.** One text of 512 scored tokens, which the model predicts very well (a perplexity of 2.3 suggests it has largely seen it), and one prompt's answer, which stays sensible mineralogy at every lean (the answers part from October's within the first 25 characters). Whether the reasoning on hard problems holds is not known from this; that needs a task the operator trusts, run at 0 and at a lean.
- The read-ahead and the upload-ahead still guess from the plain scores and are right less often under a lean (upload-ahead 90 → 75 %, read-ahead 75 → 54 % at 0.5); a lookahead that applied the lean itself would guess better. Not built.
- The lean is off unless `LLAMA_MOE_STREAM_ROUTE_LEAN` is set; the loader prints a warning when it is.

## Step 25: lossless packing of the expert weights (2026-11-29 evening)

The operator (2026-11-29, after step 24): "That is a very big lever. Go ahead with the lossless compression build." The stall is the layer's bytes going up the two links, so fewer bytes are less stall, whatever the routing; it adds to the lean.

**The codec** (`pack_probe.py` measured it on 45 slabs of five layers before anything was built: packed / raw 0.913 on average, 0.925 at worst, 0.864 at best; tables, offsets and padding included):
- An MXFP4 block is 17 bytes: one shared exponent and 16 bytes of 4-bit codes. Every byte is Huffman-coded with one of two tables (exponent bytes, which take 3–10 values a slab, get 1.1–2.5 bits; code bytes 7.1–7.7), no code longer than 12 bits so that one table lookup decodes a byte.
- The stream is cut into chunks of 32 blocks (544 bytes), each starting on a byte, with a table of the chunks' offsets in front, so a card decodes all 6,144 chunks of a piece at once, one thread a chunk.
- One pair of tables per (layer, weight), built from a sample of its experts.
- A weight is packed as the two halves the two cards hold (the tensor split of `-ts 1,1`), each piece on its own: a piece goes to one card as one copy and is decoded there into the slot.

**The parts.** `moe_pack.cpp` / `moe_pack.py`: the encoder (a `.pack` file a layer, every piece decoded again and compared before it is written) and its reference decoder. In the CUDA backend: the decode kernel and `ggml_backend_cuda_moe_unpack()`. In the two-card backend: a helper that names a card's own tensor behind a split one. In the loader, `LLAMA_MOE_STREAM_PACKED=<dir>`: reads, the RAM cache and the read-ahead handle packed records; a load copies each piece to its card and decodes it there, all launched without waiting and waited for once. `LLAMA_MOE_STREAM_PACKED_VERIFY=1` reads every decoded slot back from the cards and compares it with the model's own file.

**Registered 2026-11-29 17:01, before the encoder exists.**
- The whole set packs to 0.91–0.92 of its 517 GB.
- The stall follows the bytes: from 4.08 ms a layer to about 3.75 ms, and a token from 324 ms to **298–305 ms (+6 to +8.5 %, about 3.3 tok/s)** on the best exact configuration. The decode on the cards runs beside the copies and should add under 0.1 ms a layer; if it adds more, the gain shrinks by that.
- The RAM cache holds 9 % more experts in the same 96 GiB.
- Exact: with the verification on, no slot differs; every text October's.
- With a lean of 0.5 on top: about 5.5 tok/s.

### Step 25, the build and its results (2026-11-29 17:00–18:00)

**The packing** (`moe_pack.py`, `/mnt/stream/mimo-v2.6-pro-rl-pack/`, 69 files): 531.4 GB of expert weights to 484.6 GB, **0.912**, in six and a half minutes on 24 threads; the encoder decoded every one of the 158,976 pieces again and compared it before writing. Early layers pack best (0.87–0.88), the rest 0.92.

**Three things went wrong on the way, in order:**
1. *The cards' pieces.* I had assumed each card holds a contiguous half of every weight. That is so for the gate and up weights (split on axis 1). The down weight is split on axis 0: each card holds half of EVERY column, 6,144 strips of 544 bytes. The loader's own check refused the first pack set at the first load. The encoder now builds a card's piece of such a weight from its strips, the file records each weight's axis and the loader compares it with the cards'. The first set (452 GiB, of no use) is moved to `/mnt/stream/mimo-v2.6-pro-rl-pack.first_layout/` and waits for the operator's word to delete; the stripe is 99 % full until then.
2. *The decode was as slow as the link.* The first complete run was exact and 1.3 % SLOWER (335.4 against 331.2 ms a token): a layer's copies took 4.26 ms where the raw ones took 4.02. `unpack_bench.cu` took the kernel apart on its own: copying a packed piece takes 0.253 ms, and the first kernel added 0.22 ms to every piece because each decoded byte waited for two reads of the card's memory and a piece's decode stood in line between two copies.
3. *The fix:* the tables in shared memory, the stream read a word at a time with the next word fetched ahead, the output written a word at a time (0.14 ms a piece), and the decodes on a second stream that waits for each copy by an event, so a decode runs while the next piece is copied: 0.275 ms a piece in the bench against 0.393, every output the same as the CPU's (`results/unpack_bench_20261129/output.txt`).

**Exactness.** `LLAMA_MOE_STREAM_PACKED_VERIFY=1` on a 16-token run, with each kernel: all 36,769 decoded slots read back from the cards equal the model's own file; 0.909 of the raw bytes went to the cards. Every text below without a lean is October's.

**Speed** (`results/stripe_window_20261129_174104.json`, `…_175056.json`; the reference is the best exact configuration, `…@pf=2@ua=1`, in the same window):

| | raw | packed | |
|---|---|---|---|
| exact | 331.53 · 331.05 ms (3.02 tok/s) | **312.65 · 316.65 ms (3.18 tok/s)** | **+5.3 %** |
| … stall a layer | 4.19 ms | 3.88 · 3.92 ms | |
| lean 0.2 (not exact) | 249.02 ms (4.02 tok/s) | 240.41 ms (4.16 tok/s) | +3.6 % |
| lean 0.5 (not exact) | 195.54 ms (5.11 tok/s) | 189.73 ms (**5.27 tok/s**) | +3.1 % |

- **It pays, +5.3 % exact,** a little under the +6 to +8.5 % registered: the bytes fell by 9 % as measured, but the last piece of a layer still waits 0.14 ms for its decode, and with a lean, where a layer has fewer loads, that wait is a larger share.
- The RAM cache holds 5,329 experts in 96 GiB where it held 5,131 (+4 %, not the 9 % I registered: a slot is as large as the LARGEST record, and the early layers' largest are barely smaller than raw).
- The reference itself is 331 ms in these windows where it was 324 ms two hours earlier (the remote session's load, as in step 23); the comparison is inside one window.
- **Still on the table:** chunks of 8 blocks in place of 32 would cut the decode from 0.14 to about 0.05 ms a piece for 0.75 % more bytes, worth perhaps 1.5 % more; it needs the format, the kernel and another packing.
- **The best configurations now:** exact `stripe@dchunk=1@chunk=128@pup=1@ram=96@slots=17@pf=2@ua=1@pack=1` (3.18 tok/s); with a lean, the same and `@lean=0.2` (4.16) or `@lean=0.5` (5.27).

## Step 26: smaller decode chunks (2026-11-29 evening)

The operator (2026-11-29): "Go ahead with the smaller decode chuncks pass." After step 25 each layer's last packed piece still waits about 0.14 ms for its decode, because one GPU thread decodes 544 bytes one after another.

- **A correction to step 25's last note.** I wrote that chunks of 8 blocks would cost "0.75 % more bytes". With format 1's offset table (4 bytes a chunk) it would cost 2.5 %, which would have eaten most of the gain. **Format 2** (`moe_pack.cpp`, "MOEPACK2") keeps one 4-byte offset a group of 32 chunks and a 1-byte length a chunk (a chunk of 8 blocks is at most 204 bytes); the card adds the lengths up across a warp (a prefix sum by shuffles). On layer 35 it costs +0.36 % bytes over format 1 (0.9236 against 0.9203 of raw).
- **The kernel, measured on its own first** (`unpack_bench2.cu`, one expert's six pieces, every output the same as the CPU's; ms a piece, card 1, card 0 alike):

| | copied and decoded on a second stream | the decode alone |
|---|---|---|
| the copy alone | 0.2537 | |
| format 1, the kernel in the build | 0.2754 | about 0.14 |
| format 1, the table loaded 16 bytes at a time | 0.2705 | |
| format 2, a thread a chunk, the table loaded 2 bytes at a time | 0.2670 | 0.082 |
| format 2, the table loaded 16 bytes at a time, 128 threads a block | **0.2614** | **0.047** |
| format 2, each warp's group staged in shared memory first | 0.2626–0.2632 | 0.052–0.054 |

  Each thread block loads its own 16 KB copy of the decode table into shared memory, and with 4× as many chunks the 2-byte loads of that copy were half the decode time. Staging the stream through shared memory gains nothing. The build takes the direct kernel with 16-byte table loads, for both formats.

**Registered 2026-11-29 18:16, before the build.** Against format 1 in the same window (312.7–316.7 ms a token in step 25):
- The decode tail of a layer falls from about 0.14 to 0.05 ms and the bytes rise 0.36 %: the stall falls by 0.05–0.10 ms a layer, **+1 to +2.5 %** a token (about 3.22–3.26 tok/s exact). Paying means more than 1 %.
- Exact: every decoded slot equal to the model's file under `pverify`, every text October's.

**A correction to step 25, found while building this.** My rewrite of `patch_packed.py` for step 25's faster kernel searched for a function name that also occurs in the header section, and left the patch with two entries for `ggml-cuda.cu`. In a Python dict the second wins, and the second paired the second decode stream with the FIRST kernel (the table read from the card's memory, a byte at a time). So step 25's +5.3 % was measured with the first kernel on its own stream, not with the word-wise kernel I described; the verification and the texts stand. The patch now has one entry, with the word-wise kernel for format 1 and the format-2 kernel; step 25's binaries are kept as `~/build/moe_stream/llama.cpp/build-pack25/` (`stripe_window.py` `build=pack25`) for this window. Both formats verified on the cards with the new kernels: 36,769 of 36,769 slots each equal to the model's file.

**Registered 2026-11-29 18:29, before the window** (raw, step 25's build on format 1, the new kernels on format 1 and on format 2, the packed arms twice each):
- New kernel, format 1, against step 25's build: **+0.5 to +2 %** (the tail of a layer from about 0.2 ms to 0.1 ms).
- Format 2 against the new kernel on format 1: **+0.5 to +1.5 %**; against step 25's build +1 to +3.5 %.
- Every text October's.

### Step 26, result (2026-11-29 18:29–18:50, `results/stripe_window_20261129_182951.json`)

| | a token (two runs) | against raw | |
|---|---|---|---|
| raw | 333.29 · 339.50 ms (2.97 tok/s) | | stall 4.27 ms a layer |
| step 25's build, format 1 (first kernel, second stream) | 315.54 · 316.49 ms (3.16) | +6.4 % | stall 3.94 ms |
| new kernels, format 1 | 307.34 · 304.74 ms (3.27) | +9.9 % | stall 3.83 ms |
| **new kernels, format 2** | **300.04 · 299.34 ms (3.34 tok/s)** | **+12.2 %** | stall 3.69 ms |

Every text October's; the misses as with upload-ahead (118,369–118,383).

- **Both steps pay more than registered:** the word-wise kernel +3.3 % over step 25's build (registered +0.5 to +2 %), format 2 another +2.1 % (registered +0.5 to +1.5 %); format 2 against step 25's build +5.5 % (registered +1 to +3.5 %). A layer's copies now take 3.66 ms for 0.912 of the raw bytes where the raw copies take 4.03–4.15: packing is close to its byte saving.
- **The best exact configuration is** `stripe@dchunk=1@chunk=128@pup=1@ram=96@slots=17@pf=2@ua=1@pack=2`: 3.34 tok/s, about 12 % over the same configuration unpacked.
- The format-1 set (`/mnt/stream/mimo-v2.6-pro-rl-pack/`, 452 GiB) is now superseded; the stripe is 99 % full with both. Removing it is the operator's call.

## Step 27: are strong leans costing anything real, and can the lean go past 0.5? (2026-11-29 evening)

The operator (2026-11-29): "I was more wondering if the stronger leans were costing anything real from the base MXFP4 or if the difference was mostly superficial. Can the lean go past 0.5?"

Step 24's comparison was one text, the head of wikitext-2, which MiMo predicts at a perplexity of 2.3 and has very likely seen; its perplexity did not move at any lean, but a memorized text may be a poor judge. And a divergence has no scale without a reference. So:
- **Three texts it cannot have seen** (`~/tmp/moe_stripe/lean_quality/`): Python from this repo written in the last two days (`text_code.txt`), English prose from these notes (`text_prose.txt`, steps 17 onward), and MiMo's own 1,024-token answer to the reference prompt (`text_reasoning.txt`, its in-distribution text). `lean_quality.py --text`; every run with format-2 packing (exact).
- **A reference for "superficial":** the NCCL build against the same exact logits. It changes nothing but the order the two cards' partial sums are added, so its divergence is what reordered arithmetic alone does (including the expert choices it happens to flip). `--reference-build build-nccl`.
- **Leans of 0.2, 0.5, 1, 2 and 4**, and a speed window at 0.5–4 on format 2.

**Registered 2026-11-29 18:50, before any of it runs.**
- The NCCL reference: mean KL divergence 0.002–0.008, the same top token on 97–99.5 % of positions, perplexity within 0.5 %.
- On the unseen texts the leans diverge more than on wikitext: mean KL divergence 0.015–0.03 at 0.2, 0.03–0.06 at 0.5, 0.05–0.12 at 1, 0.1–0.3 at 2, 0.3–1 at 4.
- **The perplexity, the measure of real cost here** (how well the model predicts text it has not seen): within 1 % at 0.2 and 0.5, up 1–3 % at 1, 3–10 % at 2, more than 10 % at 4.
- Speed with format 2: about 185 ms a token at 0.5 (5.4 tok/s), 140 at 1 (7), 105 at 2 (9.5), 80 at 4 (12); the floor is the ~36 ms a token outside the loads (about 27 tok/s).
- Reading I will use: a lean whose perplexity change is inside the NCCL reference's (or inside the run's own error) costs nothing measurable; one that raises it beyond both costs something real.

### Step 27, the speed past 0.5 (2026-11-29 18:50–19:06, `results/stripe_window_20261129_185043.json`, format 2)

| lean | a token | gen tok/s | loads (256 tokens) | stall a layer |
|---|---|---|---|---|
| 0 (exact, twice) | 305.42 · 305.40 ms | 3.27 | 118,370 | 3.78 ms |
| 0.5 | 182.53 ms | 5.48 | 65,289 (−45 %) | 2.02 ms |
| 1 | 142.57 ms | 7.01 | 47,493 (−60 %) | 1.44 ms |
| 2 | 103.16 ms | 9.69 | 28,644 (−76 %) | 0.86 ms |
| 4 | 83.79 ms | 11.94 | 16,935 (−86 %) | 0.54 ms |

- Within a few per cent of the registered 185 / 140 / 105 / 80 ms. The lean can go as far as one likes; past 2 the gain flattens towards the ~36 ms a token outside the loads.
- Read off the answers (one prompt, not a measurement): at every lean the answer is still sound carbonate mineralogy; at 2 it lists the calcite and aragonite bands correctly, at 4 it gives the textbook ranges of the four carbonate modes. The answers part from the exact one within the first 7–141 characters.
- (The exact reference ran at 305.4 ms here against 299.7 ms an hour earlier; the remote session's load, as before.)

### Step 27, result: what the leans cost (2026-11-29 19:00–20:45; `results/lean_quality_code_20261129_190045/`, `…_prose_20261129_194029/`, `…_reasoning_20261129_202006/`)

Each text against the exact configuration's own logits (format-2 packing on in every run, which is exact). The perplexity ratio and its error are `llama-perplexity`'s own, paired token by token; 768 scored tokens for code and prose, 512 for the reasoning. The exact model's perplexity: code 3.25, prose 8.94, its own reasoning 1.55.

| | perplexity against exact: code / prose / reasoning | mean KL divergence | the same top token | loads (code) |
|---|---|---|---|---|
| **NCCL build, exact configuration (the reference)** | +1.2 ± 0.8 / −1.1 ± 1.0 / +0.3 ± 0.6 % | 0.014 / 0.036 / 0.011 | 95.9 / 91.6 / 96.7 % | 563,501 |
| lean 0.2 | +2.1 ± 1.1 / −2.6 ± 1.6 / −0.7 ± 0.6 % | 0.027 / 0.051 / 0.018 | 94.8 / 89.8 / 96.7 % | 415,123 |
| lean 0.5 | +1.1 ± 1.2 / −1.6 ± 1.5 / +0.3 ± 1.0 % | 0.033 / 0.071 / 0.028 | 95.2 / 87.7 / 96.1 % | 309,908 |
| lean 1 | +1.2 ± 1.4 / +2.1 ± 1.7 / **+3.3 ± 1.3 %** | 0.048 / 0.105 / 0.040 | 93.6 / 86.7 / 94.9 % | 215,161 |
| lean 2 | **+7.7 ± 2.4 / +7.1 ± 3.5 / +8.9 ± 1.9 %** | 0.123 / 0.259 / 0.094 | 88.4 / 77.4 / 91.8 % | 121,809 |
| lean 4 | **+43 ± 6 / +58 ± 8 / +57 ± 7 %** | 0.443 / 0.726 / 0.419 | 76.3 / 60.5 / 80.4 % | 65,506 |

- **The reference changes the picture, and my registration was wrong about it.** I expected reordered arithmetic to diverge by a KL of 0.002–0.008 with the same top token on 97–99.5 % of positions. It diverges by 0.011–0.036 and agrees on only 91.6–96.7 %: the expert choices are discrete, so a last-bit difference in one layer flips an expert and everything after it. Disagreeing with the exact model on several per cent of tokens is therefore not, by itself, damage; NCCL does as much and nobody would call it a worse model.
- **Up to a lean of 0.5 nothing measurable is lost.** The perplexity changes are inside their errors and scatter around zero (−2.6 to +2.1 %), as NCCL's do (−1.1 to +1.2 %). The divergence is 1.4–2.7 times NCCL's and the top-token agreement 0–4 points lower. My registration (within 1 %) holds for the mean, not for every text.
- **At 1 the cost is small but probably real:** all three perplexities rise (+1.2, +2.1, +3.3 %; together about +2.2 ± 0.8 %), the reasoning text's on its own by 2.5 errors. Registered +1 to +3 %.
- **At 2 the cost is real:** +7 to +9 % on every text, three to five errors each; registered 3–10 %. **At 4 the model is worse:** +43 to +58 %, and it agrees with itself on only 60–80 % of tokens.
- So the operator's reading is right as far as 0.5: what the lean changes there is the kind of difference that reordered arithmetic makes. Beyond 1 it is a cost in how well the model predicts text it has not seen.
- **What this does not measure:** accuracy on reasoning tasks in free generation. These are teacher-forced, token by token; small differences could compound over 1,000 tokens of reasoning, though NCCL's do as well. One prompt's answers stay sound mineralogy at every lean up to 4.
- **The trade, on format 2:** exact 3.3 tok/s; **lean 0.5 5.5 tok/s with no measurable cost**; lean 1 7.0 tok/s for about 2 % perplexity; lean 2 9.7 tok/s for about 8 %.

## Step 28: the decode kernel, the alternatives to it, and what the lean does (2026-11-29, night)

The operator (2026-11-29): "Which kernel did you use? Are there competative kernels to also test? Can you explain what the lean mechanism does to achieve the speedup?"

**The kernels in use.** The expert matrix products are llama.cpp's own, unchanged: at one token a layer's eight experts go through `mul_mat_vec_q` with the MXFP4 × Q8_1 dot product (`vec_dot_mxfp4_q8_1`), reading the weights from the cache slots. The decode of the packed weights is mine, `k_moe_unpack2` in `patch_packed.py`: a canonical Huffman code with two tables (a block's exponent byte, its sixteen code bytes) and codes of at most 12 bits, so one lookup in a 4,096-entry table decodes a byte. One GPU thread a chunk of 8 blocks (136 output bytes); a warp's 32 threads find their start in the stream by adding up the chunks' lengths with shuffles. Each block of 128 threads copies the 16 KB of tables into shared memory 16 bytes a load; the stream is read 32 bits at a time with the next word fetched ahead, and the output written 32 bits at a time. It runs on a second CUDA stream that waits for each piece's copy by an event, so a piece is decoded while the next is copied.

**How much better could any lossless coder do?** (`entropy_bounds.py`, `results/codec_bench_20261129/entropy_bounds.txt`, 27 slabs of three layers):
- The order-0 entropy of the packer's own model (exponent byte and code bytes apart) is 3.80 bits a weight, **0.894** of MXFP4's 4.25; the packer reaches 0.915 over the whole model. The 2 % between is Huffman's whole-bit codes (an exponent byte carries 0.6–2.2 bits but costs at least 1) and the chunks' lengths and padding.
- A coder that models context gains a little more: a code byte given its block's exponent carries 0.07–0.33 bits less than on its own (7.54 against 7.62 in most layers); given the byte before it 0.01–0.1 less; given its position in the block nothing; the nibbles of a byte are nearly independent. With the best context for each, **0.881**.
- So any coder can save at most about 3.5 % more bytes than the packer, a practical one perhaps half of that.

**nvCOMP, NVIDIA's GPU compression library** (`nvcomp_bench.cu` / `.py`, `nvidia-nvcomp-cu12` 5.0.0.6 in a scratch environment, `results/codec_bench_20261129/nvcomp_bench.txt`): its rANS coder is the strongest general GPU entropy coder at hand. On one expert's six pieces, every round trip exact:

| layer 35, expert 7 | of raw | decode of a piece |
|---|---|---|
| the packer, format 2 | **0.923** | **0.047 ms** |
| nvCOMP rANS on the bytes as they are, chunks of 16 KiB – 1 MiB | 0.993 – 0.946 | 0.046 – 0.129 ms |
| nvCOMP rANS, exponent and code bytes as two streams, chunks of 256 KiB | 0.925 | 0.059–0.067 ms, then a pass to interleave them again |
| nvCOMP rANS, the two streams, code chunks of 1 MiB | 0.911 | 0.145 ms |

Layers 3 and 66 the same way. On the bytes as they are it loses 3–7 %: one table for all bytes throws away what the exponent byte's low entropy gives. Split like the packer it reaches the packer's size at a third more decode time, and is 1.3 % smaller only with chunks so large that its decode takes three times as long. On a layer 1.3 % fewer bytes is about 0.05 ms of the 3.66 ms of copies, and the longer decode adds 0.1 ms to the tail: nvCOMP loses here. Not tested, and why: DietGPU (Meta's GPU rANS) is the same kind of coder; DFloat11's decoder is a Huffman decoder like this one with smaller tables (it codes BF16 exponents); self-synchronizing Huffman decoders do without the lengths, which cost 1.2 %. None of them can pass the bound above. The one candidate with room is a coder of my own: rANS with the code bytes' tables chosen by the block's exponent, which could take the packer from 0.915 to about 0.89 for perhaps 2 % of speed, if its decode is as fast.

**What the lean does.**
- In every layer the router scores all 384 experts from the token's state and the top 8 run; their outputs are mixed by weights from those scores (MiMo: a sigmoid of the score, then a per-expert selection bias for the choice only, the eight weights normalized).
- The cards hold only 17 of a layer's 384 experts. Every chosen expert that is not among them has to be loaded (20 MB: from the RAM cache or the drives, then over the links) before the layer can run, and that is 90 % of a token's time.
- The lean adds d to the score of every expert already in the layer's slots, for the choice of the eight only. The mixing weights stay the router's own. So where a loaded expert's score is within d of the eighth choice that is not loaded, the loaded one runs in its place, mixed in by its own (slightly lower) weight.
- That is cheap because the choices near the cut are close: a token's 384 scores spread by about one logit, and the experts ranked 7th to 12th sit within small fractions of that. The replay of step 22 kept 99.5 % of the router's weight at d = 0.2 while changing 16 % of the chosen experts.
- It feeds itself: an expert that is kept in a slot is a candidate again at the next token, so the slots' hit rate rises and the loads fall (on format 2, 118,370 loads in 256 tokens exact, 65,289 at 0.5, 28,644 at 2). A token is about 36 ms plus 69 times the stall, and the stall follows the loads: 3.78 ms a layer exact, 2.02 at 0.5, 0.86 at 2, hence 305 → 183 → 103 ms a token.
- What it costs is that a token is computed with a somewhat different set of experts. Up to 0.5 the swapped experts are ones the router barely preferred and the perplexity does not move (step 27); from about 1 on the lean starts replacing experts that mattered.
- One thing it leaves on the table: the read-ahead and the upload-ahead still guess from the plain scores, so under a lean they guess less well (upload-ahead 90 → 75 % used at 0.5). A lookahead that applies the lean as well would guess better.

## Step 29: a little lean in the guesses as well (2026-11-29, night)

The operator (2026-11-29): "Let's see a how a little lean in the other areas works as well. If an old pack set needs to be deleted you should delete it without my permission if it can be recreated from what we have on disc. Consider it a standing permission for this Mimo side project."

- **Deleted under that permission:** the format-1 pack set (`/mnt/stream/mimo-v2.6-pro-rl-pack/`, 452 GiB, superseded by format 2). `moe_pack.py --format 1 --out /mnt/stream/mimo-v2.6-pro-rl-pack` rebuilds it from the GGUF on the stripe in about seven minutes. The stripe has 471 GiB free.
- **The change** (`patch_route_lean.py`): the read-ahead and the upload-ahead guess the next layer's experts from a lookahead, the next layer's router applied to this layer's input (step 18). Under a routing lean they guessed the plain choice, not the leaned one (step 28's last point). `LLAMA_MOE_STREAM_LOOKAHEAD_LEAN=<d2>` (`stripe_window.py` `lalean=`) puts d2 on the lookahead's score of every expert in the next layer's slots, from the same input the router's lean comes from. That input is now a 0/1 marker of the slots, which the router scales by its lean and the lookahead by its own.
- **Gate** (OLMoE, CPU, `results/gate_20261129_lookahead_lean/`): with the routing exact and a lookahead lean of 0.2 the text is the exact one and more of the guesses are used (read-ahead 80.5 → 88.6 %, upload-ahead 93.9 → 95.3 %). With a routing lean of 0.2 the new build gives step 24's text (five runs over the two builds), so the marker routes the same.
- **Found by the gate: a routing lean with the guessing paths on is not quite deterministic.** One run in six gave another text. Under a lean a token's routing depends on which experts are in the slots, and whether a guessed load is still in flight changes which slot is given up next (a loading slot is never evicted). Without the read-ahead and the upload-ahead the lean runs are identical. It does not touch the exact path, whose output never depends on the slots.

**Registered 2026-11-29 22:56, before the window** (format 2, the best configuration, `pack=2`):
- Routing exact, lookahead lean 0.2 or 0.5: the output stays October's; speed level to −2 % (the leaned guesses skip experts that are in the slots anyway, so fewer get guessed and the guesses that remain are the uncached ones the plain lookahead also had).
- Routing lean 0.5, lookahead lean 0.5: the guesses are used more (upload-ahead 75 → 85 %+), **+2 to +5 %** over the routing lean alone (182.5 ms); with 0.25 about half of that. Routing lean 1 with lookahead lean 1: +3 to +7 % over lean 1 alone (142.6 ms).
- A run-to-run spread of a per cent or so in the lean arms, from the nondeterminism above.

### Step 29, result (2026-11-29 22:56–23:37; `results/stripe_window_20261129_225629.json`, `…_231424.json`)

| arm (format 2) | a token, every run | mean | read-ahead: read, used | upload-ahead: issued, used |
|---|---|---|---|---|
| routing exact | 305.4 · 305.5 · 305.5 ms | 305.5 | 38,180, 74 % | 21,242, 90 % |
| exact, lookahead lean 0.2 | 300.5 | | 32,041, 78 % | 18,243, 91 % |
| exact, lookahead lean 0.5 | 299.8 · 312.4 · 312.2 | (see below) | 24,400, 83 % | 14,389, 93 % |
| exact, lookahead lean 1 | 316.8 · 316.9 | 316.8 (−3.6 %) | 16,098, 91 % | 10,300, 95 % |
| routing lean 0.5 | 182.6 · 178.3 · 179.4 · 183.3 | 180.9 | 31,800–32,500, 49–52 % | 21,500, 73–75 % |
| lean 0.5, lookahead 0.25 | 174.4 · 174.6 · 181.7 | **176.9 (+2.3 %)** | 26,000–27,600, 55–58 % | 18,000, 84–86 % |
| lean 0.5, lookahead 0.5 | 176.5 · 179.2 | 177.9 (+1.7 %) | 20,000–21,100, 69–71 % | 15,000, 91 % |
| routing lean 1 | 136.9 | | 30,703, 39 % | 21,582, 66 % |
| lean 1, lookahead 1 | **130.9 (7.64 tok/s)** | (+4.6 %) | 12,926, 74 % | 11,316, 92 % |

Every exact-routing text is October's.

- **With the routing exact a lookahead lean costs speed** (registered: level to −2 %): −2.2 % at 0.5 and −3.6 % at 1, each repeating to 0.2 ms. The lean pushes experts that are in the slots anyway into the lookahead's top places, so fewer uncached experts get guessed. The remaining guesses are more often right, but more of the reads now fall inside the stall (read time a load 0.70 → 0.90 → 1.01 ms). The first window's 299.8 ms at 0.5 made the same guesses to within three (24,395 read-aheads) and ran while the remote session loaded card 0 less (encoder 5.5 % against about 7 %), its links at 27.2 GB/s against 26.2; it is the session, not the lean.
- **Under a routing lean it pays a little:** +2.3 % at 0.5 with a lookahead of 0.25, +1.7 % with 0.5 (registered +2 to +5 %), and +4.6 % at 1 with a lookahead of 1 (registered +3 to +7 %; single runs). The guesses are used far more often (upload-ahead 74 → 91 %, read-ahead 50 → 70 %), and they drop the experts the leaned router would have passed over for a loaded one.
- The lean arms spread by ±1.4 % run to run (178.3–183.3 ms at 0.5), the nondeterminism found in the gate; the gains at 0.5 are one to two of those spreads, so they are probable, not certain.
- **Settings now:** exact `…@pack=2` with no lookahead lean (3.27–3.34 tok/s depending on the remote session); divergent `…@pack=2@lean=0.5@lalean=0.25` (176.9 ms, 5.65 tok/s) and `…@lean=1@lalean=1` (7.64 tok/s, with step 27's ~2 % perplexity cost of the routing lean of 1).

## Step 30: the lean with the lookahead lean, on step 27's quality test (2026-11-29/30, night)

The operator (2026-11-29): "... if you can the best looking lean + lookahead configs on the same perplexity testing you used for just the lean to see where exceptable divergence lies." The lookahead lean changes which experts are loaded early, so under a routing lean it changes which are in the slots at the start of a token, and with that the routing. Step 27's three unseen texts and its saved exact logits (`lean_quality.py --base`), one exact run of this build against them as a control on the reasoning text, and these settings (routing : lookahead): 0.5 : 0.25 and 0.5 : 0.5 (step 29's best at 0.5), 1 : 1 and 1 : 0.5, and the plain 0.5 and 1 once more, which also shows how far a lean's numbers move between runs (the leaned runs are not deterministic, step 29).

**Registered 2026-11-29 23:44, before the runs.**
- The control: zero divergence and 100 % agreement (the exact path did not change).
- A lookahead lean leaves the cost of its routing lean where it is: within about one error of the plain lean's perplexity change at the same routing lean, on every text. I.e. 0.5 : 0.25 and 0.5 : 0.5 cost nothing measurable, 1 : 1 and 1 : 0.5 about +2 %, like step 27's 0.5 and 1.
- The repeats of the plain 0.5 and 1 land within one error of step 27's numbers.

### Step 30, result (2026-11-29 23:44 – 2026-11-30 01:09; `results/lean_quality_reasoning_20261129_234415/`, `…_code_20261130_000930/`, `…_prose_20261130_003945/`)

The control, this build's exact configuration against step 27's saved exact logits on the reasoning text: mean KL divergence 0.000000, the same top token on 100 % of positions, perplexity 1.545446 against 1.5454. The saved logits stand for this build. Then, every setting against them (perplexity change ± its paired error):

| routing : lookahead lean | code | prose | reasoning | mean KL divergence | the same top token |
|---|---|---|---|---|---|
| 0.5 : 0 (step 27's setting again) | +0.9 ± 1.3 % | −1.3 ± 1.5 % | +0.2 ± 0.9 % | 0.032 / 0.078 / 0.028 | 95.0 / 88.2 / 95.3 % |
| **0.5 : 0.25** | +1.0 ± 1.2 | −2.1 ± 2.0 | −0.7 ± 0.9 | 0.034 / 0.085 / 0.030 | 93.5 / 88.0 / 96.3 |
| 0.5 : 0.5 | +1.1 ± 1.2 | −1.0 ± 1.3 | +0.4 ± 1.0 | 0.033 / 0.069 / 0.029 | 94.0 / 87.5 / 96.9 |
| 1 : 0 (step 27's setting again) | +1.6 ± 1.5 | −1.6 ± 2.2 | +1.2 ± 1.3 | 0.053 / 0.124 / 0.040 | 92.7 / 84.6 / 96.1 |
| 1 : 0.5 | +1.8 ± 1.5 | +2.4 ± 1.9 | +3.3 ± 1.1 | 0.049 / 0.121 / 0.036 | 92.5 / 85.0 / 95.7 |
| **1 : 1** | +1.6 ± 1.5 | +1.8 ± 1.8 | +1.3 ± 1.2 | 0.051 / 0.114 / 0.042 | 92.2 / 84.4 / 94.7 |

(Step 27 for comparison, the plain leans: 0.5 gave +1.1 / −1.6 / +0.3 %, 1 gave +1.2 / +2.1 / +3.3 %.)

- **The lookahead lean adds no cost of its own** (as registered). At a routing lean of 0.5 all three variants scatter around zero inside their errors, as step 27's did. At 1 all of them sit above zero: over the four lean-1 measurements on each text, about +1.6 % (code), +0.7 % (prose), +2.3 % (reasoning).
- **The repeats move.** The plain lean of 1 on the prose went from +2.1 % in step 27 to −1.6 % here, the reasoning text from +3.3 % to +1.2 %. A leaned run is not deterministic (step 29), so its perplexity change carries a spread of one to two points on top of its error. Settings closer together than about 2 % cannot be told apart by one run each.
- **Where acceptable divergence lies, by this test:** a routing lean of 0.5, with a lookahead lean of up to 0.5, costs nothing measurable (−2.1 to +1.1 % around zero, like reordered arithmetic in step 27). A routing lean of 1, with or without a lookahead lean, costs about 1.5–2 % perplexity. Step 27 put 2 at 7–9 % and 4 at about 50 %. So with these numbers: **0.5 : 0.25 (5.65 tok/s) is free, 1 : 1 (7.64 tok/s) costs about 1.5–2 %**, and beyond 1 the cost grows quickly.

## Step 31: OpenZL, and a third pack format from what it shows (2026-11-30, night)

The operator (2026-11-29): "... if you can use OpenZL from meta to pack the weights better before the huffman decode?"

**What OpenZL is and where it can sit.** OpenZL (Meta, github.com/facebook/openzl, v0.3.0 of 2026-09-28, built in `~/tmp/moe_stripe/openzl/src`) compresses data whose format it is told (SDDL, a data description language) by splitting it into typed streams and searching a graph of transforms and entropy coders for each (ACE training). Its decoder runs on the CPU. It cannot sit in front of the cards' Huffman decode: its output is already entropy-coded (a second entropy coder finds nothing to take), and decoding it on the CPU would send raw bytes over the links, which are the wall. What it can do is say how small a format-aware coder gets these bytes, and so what the packer leaves.

**Measured so far** (`~/tmp/moe_stripe/openzl/desc/`: an MXFP4 piece as blocks of an exponent byte and 16 code bytes, as bytes; the same with every byte position a field of its own; layer 35, expert 7, piece 0, 3.34 MB):
- generic profiles: `serial` (zstd) 0.948 of raw, `u8` 0.944;
- the block description, trained on the piece itself (`--train-inline`, 5.5 minutes of ACE search): **0.903**, round trip exact, decoded on the CPU at 119 MB/s; the per-position description 0.906 (642 MB/s). The description with the code bytes as a numeric array fails inside OpenZL's struct conversion.
- The format-2 packer gets **0.923** on the same layer. OpenZL lands at the order-0 bound of step 28 (about 0.90 for this layer) and the per-position split gains nothing: it finds no structure the packer misses, it only codes it 2 % tighter. Held-out training (12 pieces of eight other experts) is still running.

**Where the packer's 2 % goes, and what a GPU format can take back** (`format3_sizes.py`, sizes only, calibrated: format 2 as modelled 0.9232 on layer 35, the file 0.9236): Huffman's whole bits on the exponent byte, the chunks' byte padding and length bytes, and one table for all code bytes where the block's exponent tells something about them (step 28). Modelled on layers 3, 35 and 66: code tables chosen by the exponent (3 classes) −0.8 %, chunks bit by bit with W-bit lengths −0.4 %, exponents coded in pairs −0.3 %; all three 0.900–0.908, within half a per cent of OpenZL.

**Format 3** (`moe_pack.cpp` "MOEPACK3", `moe_pack.py --format 3`): format 2 plus the first two (the pairs need an escape path for 0.3 %, left out). Three layers packed (every piece decoded again and compared): layer 3 0.8923 (−0.31 % against format 2), layer 35 0.9128 (−1.17 %), layer 66 0.9121 (−1.43 %). `unpack_bench3.cu`: the card decodes one expert's six pieces to the raw bytes exactly (timed later, on idle cards). `patch_packed.py` reads format 3 (`k_moe_unpack3`; its tables are 32 KB in shared memory instead of 16).

**Registered 2026-11-30 00:33, before format 3 is timed on the model:** the whole model packs to about 0.903 of raw (format 2: 0.9153); the bytes over the links fall by about 1.2 %; with the decode as fast as format 2's or nearly, **+0.7 to +1.5 %** a token over format 2 (exact, every text October's, every slot equal to the model's file under `pverify`).

### Step 31, results (2026-11-30 00:00–01:41; `results/openzl_20261130/`, `results/stripe_window_20261130_011329.json`, `…_012918.json`)

**OpenZL held out** (trained on 12 pieces of layer 35 from eight other experts: 57 minutes of ACE search for the block description, 5 for the per-position one; then compressed and decompressed on the CPU, every round trip exact). The plan it found splits the code bytes into 4-bit values (`zl.bitunpack`, 4) and tokenizes and clusters the streams before its entropy coders (`blocks_bytes.inspect.json`).

| layer, expert | format 2 | **format 3** | OpenZL, block description | OpenZL, per position |
|---|---|---|---|---|
| 3, 7 | 0.9165 | 0.9057 | 0.8939 | 0.9015 (piece 0) |
| 35, 7 | 0.9231 | 0.9127 | 0.9032 | 0.9056 (piece 0) |
| 35, 101 | 0.9246 | 0.9133 | 0.9046 | |
| 66, 7 | 0.9258 | 0.9116 | 0.9062 | 0.9100 (piece 0) |

OpenZL compresses at 44 MB/s and decompresses at about 250 MB/s on one core. Format 3 takes half of the 2 % that OpenZL keeps over format 2. The rest is mostly what parallel decoding costs, the per-chunk lengths, plus Huffman's whole bits where OpenZL's coders use fractions.

**Format 3 on the whole model:** 481.2 GB, **0.9056** of raw (format 2: 0.9153; registered about 0.903). Verified on the cards: all 36,769 decoded slots of a 16-token run equal the model's file, 0.9036 of the raw bytes sent. Its kernel decodes a piece in 0.055 ms against format 2's 0.047 (its tables are 32 KB), but the pipelined time a piece is lower (0.260 against 0.261 ms, `unpack_bench3.cu`).

**Speed** (the second window ran with no remote session connected, the card-0 encoder at 0 %; the first had a session connecting partway and is confounded by it):

| | format 2 | format 3 | |
|---|---|---|---|
| exact (three runs each) | 297.68 · 297.27 · 297.44 ms | **289.99 · 290.39 · 290.16 ms (3.45 tok/s)** | **+2.5 %** |
| lean 0.5, lookahead 0.25 | 169.43 ms | 165.93 ms (6.03 tok/s) | +2.1 % |
| lean 1, lookahead 1 | 129.33 ms | 121.61 ms (8.22 tok/s) | +6.3 % (single runs; ±1.4 % run to run) |

Every exact text October's. **Format 3 pays more than registered** (+0.7 to +1.5 %): the links carry 28.7 GB/s while copying against 28.0, so the smaller pieces also keep the links busier. **The best exact configuration is now** `stripe@dchunk=1@chunk=128@pup=1@ram=96@slots=17@pf=2@ua=1@pack=3`: 3.45 tok/s with no remote session connected.

Format 2's set was deleted under the operator's standing permission (`moe_pack.py --format 2` rebuilds it in about seven minutes); the stripe holds the GGUF and format 3, 476 GiB free.

## Step 32: the speed ceiling, and the cards' free memory (2026-11-30)

The operator (2026-11-30): "One can you measure the model speed with the initial experts frozen on to the gpu so that we know the max speed achieveable on this setup? Also, do the cards have any extra space on them with the experts fully loaded?"

- **Frozen experts:** a routing lean of 1,000 logits with the read-ahead and the upload-ahead off. After a layer's first token every expert already in its slots outranks every other, so the router only ever picks among them, and nothing is loaded again: the experts of the first token stay frozen on the cards. The output is meaningless; the speed is what the setup does with no loads at all. Arms: the best exact configuration (format 3) as reference; frozen unpacked; frozen with format 3; frozen with the guessing paths on and a lookahead lean of 1,000 (to see that they then load nothing either).
- **Free memory:** `nvidia-smi` every half second through the window, each card's memory in use against its 24,576 MiB.

**Registered 2026-11-30 01:30:** zero loads after the first token; a token is then the ~36 ms outside the loads (24 ms of the cards computing, step 17), **25–30 tok/s**, and the packing makes no difference. Memory at 17 slots: card 0 about 0.9 GB free (the desktop holds 0.6 GB of the card), card 1 about 1.9 GB; a slot needs 0.69 GB on each card, so an 18th slot fits on card 1 only.

### Step 32, result (2026-11-30 01:48–01:53, `results/stripe_window_20261130_014840.json`, `results/frozen_20261130/`; no remote session connected)

| arm | a token | gen tok/s | prompt, a token | loads in the run |
|---|---|---|---|---|
| the best exact configuration (format 3) | 290.21 ms | 3.45 | 292.5 ms | 118,375 |
| **experts frozen** (routing lean 1,000, no read-ahead or upload-ahead) | **31.32 ms** | **31.9** | 40.0 ms | 621 (the first token's) |
| frozen, format 3 | 32.66 ms | 30.6 | 39.7 ms | 621 |
| frozen, read-ahead and upload-ahead on, lookahead lean 1,000 | 36.72 ms | 27.2 | 42.5 ms | 625 |

- **The ceiling of this setup is about 32 tok/s** (registered 25–30): with nothing to load a token takes 31.3 ms, the cards' computing and the host's share of it. The exact configuration is at 11 % of that; the stall is everything between.
- **Found on the way: the guessing paths cost about 5 ms a token on their own** (36.7 against 31.3 ms, while guessing nothing: every guess is an expert already in a slot). **Corrected 2026-11-30 (step 36):** the 36.7 ms run was packed and the 31.3 ms one was not; against the packed frozen run (32.7 ms) the guessing paths cost 4.1 ms a token, and the packing 1.3 ms with nothing to decode (one short run each). The lookahead is a small matrix product and a top-k a layer, but its result has to come back to the host for every layer. In a normal exact token that is 1.8 % of 290 ms; at a routing lean of 1 about 4 % of 122 ms. Fetching it together with the layer's routing would take most of it back.
- **Free memory**, at the busiest moment of generation (537 samples): card 0 uses 23,512 of 24,576 MiB, **1,064 MiB free** (of which the desktop takes about 620 MiB when idle); card 1 22,910 MiB, **1,666 MiB free**. One slot more needs 660 MiB on each card (three weights' halves, 10.03 MB a layer, 69 layers). So an 18th slot should fit while no remote session is connected; step 23's attempt failed by under 200 MiB with one connected. Not yet tried this way. **Corrected 2026-11-30 (step 34):** `nvidia-smi`'s "used" leaves out the 453 MiB a card the driver reserves, so the free memory at that moment was 615 MiB on card 0 and 1,222 on card 1; with the desktop on card 0 an 18th slot does not fit there (the registration, about 0.9 GB free on card 0 and an 18th slot on card 1 only, was the closer reading).

## Step 33: the lean from 0.5 to 1 in steps of 0.1 (2026-11-30)

The operator (2026-11-30): "Can you run ,1 increments between a .5 lean and a 1 lean? I would like to know a more exact number for when the lean stops being cheap on quality." Routing leans 0.6, 0.7, 0.8 and 0.9 on step 27's three texts against its saved exact logits (`run_step33.sh`), each twice, because a leaned run moves by one to two points between runs (step 30). The lookahead lean is left at 0: step 30 found it adds no cost.

**Registered 2026-11-30 01:30:** pooled over the three texts and both passes, the perplexity change climbs from about zero at 0.5 to about +1.5–2 % at 1. I expect the first lean whose pooled change sits more than one pooled error above zero at 0.7 or 0.8. With these errors (about ±0.6 % pooled a lean) the knee can be placed to about ±0.1, not finer.

**Extended while it ran** (the operator, 2026-11-30: "With that in mind it might make sense to plot out the shape between 1 and 2 by tenths as well."): routing leans 1.1 to 1.9 by tenths on the same three texts, once each (`run_step33b.sh`; above 1 the costs are larger than the one-to-two-point spread between runs), and afterwards a speed window over every tenth from 0.5 to 2 (format 3, lookahead lean equal to the routing lean) so that each cost has its speed. Registered 2026-11-30 02:55: the pooled perplexity change climbs from about +1.6 % at 1 to about +8 % at 2 (step 27); I expect it to grow faster than linearly (+3 % near 1.4, +5 % near 1.7), as the jump from 2 (+8 %) to 4 (+50 %) suggests.


### Step 33, results (2026-11-30 01:53–05:24; `results/lean_quality_{reasoning,code,prose}_20261130_015324/`, `…_020524/`, `…_022405/` (first pass), `…_024249/`, `…_025455/`, `…_031334/` (second pass), `…_033216/`, `…_035322/`, `…_042512/` (1.1 to 1.9); the speed window `results/stripe_window_20261130_045724.json`; the table from `lean_knee.py --speed results/stripe_window_20261130_045724.json`, saved in `results/lean_knee_latest.json`)

Every routing lean on the three unseen texts against the exact logits, steps 27, 30 and 33 pooled (per text the mean of its runs; over the texts inverse-variance), with the KL divergence and the share of positions where exact's top token stays on top (mean over the texts), and each lean's speed in one window (format 3, lookahead lean equal to the routing lean, 256 tokens, one run a lean; the exact reference twice, 289.8 and 289.2 ms, opening and closing the window). The fit is cost = 1.689 % × lean^2.42 (weighted least squares over every lean, χ² 11.9 on 16 degrees of freedom).

| routing lean | perplexity change, pooled | fitted | mean KL divergence | same top token | a token | tok/s | × exact | slot hits |
|---|---|---|---|---|---|---|---|---|
| NCCL (reordered arithmetic, harmless) | +0.31 % | | 0.0201 | 94.7 % | | | | |
| 0 (exact) | | | | | 289.5 ms | 3.45 | 1.00 | 37.4 % |
| 0.2 | −0.25 ± 0.53 % | +0.03 % | 0.0320 | 93.7 % | | | | |
| 0.5 | +0.13 ± 0.47 % | +0.32 % | 0.0451 | 92.9 % | 166.8 ms | 5.99 | 1.73 | 66.3 % |
| 0.6 | +0.68 ± 0.44 % | +0.49 % | 0.0467 | 92.2 % | 155.8 ms | 6.42 | 1.86 | 69.0 % |
| 0.7 | +1.30 ± 0.50 % | +0.71 % | 0.0528 | 91.9 % | 147.0 ms | 6.80 | 1.97 | 71.1 % |
| 0.8 | +0.76 ± 0.53 % | +0.98 % | 0.0576 | 91.7 % | 133.9 ms | 7.47 | 2.16 | 74.2 % |
| 0.9 | +1.43 ± 0.59 % | +1.31 % | 0.0620 | 91.9 % | 128.5 ms | 7.78 | 2.25 | 75.6 % |
| 1.0 | +1.61 ± 0.68 % | +1.69 % | 0.0681 | 91.4 % | 124.8 ms | 8.02 | 2.32 | 76.8 % |
| 1.1 | +3.38 ± 0.98 % | +2.13 % | 0.0796 | 90.2 % | 116.8 ms | 8.57 | 2.48 | 78.6 % |
| 1.2 | +4.00 ± 0.97 % | +2.63 % | 0.0850 | 90.0 % | 107.8 ms | 9.28 | 2.68 | 80.7 % |
| 1.3 | +4.05 ± 0.99 % | +3.19 % | 0.0878 | 89.4 % | 100.6 ms | 9.94 | 2.88 | 82.2 % |
| 1.4 | +4.02 ± 1.08 % | +3.81 % | 0.0983 | 88.2 % | 98.8 ms | 10.12 | 2.93 | 83.0 % |
| 1.5 | +4.70 ± 1.09 % | +4.51 % | 0.0991 | 89.0 % | 94.7 ms | 10.56 | 3.06 | 84.2 % |
| 1.6 | +5.65 ± 1.30 % | +5.27 % | 0.1149 | 87.2 % | 92.8 ms | 10.77 | 3.12 | 84.7 % |
| 1.7 | +4.05 ± 1.27 % | +6.10 % | 0.1226 | 87.1 % | 86.8 ms | 11.51 | 3.33 | 86.1 % |
| 1.8 | +6.78 ± 1.32 % | +7.01 % | 0.1399 | 86.6 % | 83.7 ms | 11.95 | 3.46 | 87.0 % |
| 1.9 | +6.20 ± 1.37 % | +7.99 % | 0.1390 | 86.9 % | 78.9 ms | 12.67 | 3.67 | 88.0 % |
| 2.0 | +8.20 ± 1.38 % | +9.04 % | 0.1586 | 85.8 % | 78.2 ms | 12.78 | 3.70 | 88.4 % |
| 4.0 | +50.5 ± 3.9 % | +48.4 % | 0.5294 | 72.4 % | 83.8 ms (format 2, step 27) | 11.94 | | |

- **There is no knee; the cost grows smoothly, about as the lean to the power 2.4.** The fitted cost reaches 0.25 % at a lean of 0.45, **0.5 % at 0.60, 1 % at 0.81, 2 % at 1.07**, 5 % at 1.57 and 9 % at 2. Read lean by lean: 0.5 is the last lean whose perplexity change (+0.13 ± 0.47 %) is level with NCCL's harmless reordering (+0.31 ± 0.42 %); 0.6 sits 1.6 errors above zero and 0.7 2.6 errors, and from 0.7 on every lean is clearly above. Registered: the first lean more than one error above zero at 0.7 or 0.8; it is 0.6 (by 1.6 errors), so the cost starts a tenth earlier than I expected. Registered +1.5–2 % at 1: +1.61 %.
- **Between 1 and 2 the cost rises faster than I registered:** +3 % is reached near 1.27 (registered 1.4) and +5 % near 1.57 (registered 1.7). The single runs scatter around the curve by one to two points, as step 30 found (1.7 reads +4.05 % between +5.65 at 1.6 and +6.78 at 1.8), so the curve, not a single lean, is the reading. Faster than linear, as registered.
- **The divergence itself grows almost in a straight line,** from 0.045 at 0.5 to 0.159 at 2 (about 0.075 a unit of lean), with the share of unchanged top tokens falling from 92.9 to 85.8 %. Even 0.2 diverges 1.6 times as much as NCCL's reordering; the perplexity, which only counts whether the change hurts, shows no cost there. The lean moves the output from the first tenth on; it starts to make it worse between 0.5 and 0.7.
- **The speed rises steadily:** 5.99 tok/s at 0.5, 8.02 at 1, 12.78 at 2 (1.73, 2.32 and 3.70 times exact), the slots' hit rate going from 37 % exact to 66, 77 and 88 %. One run a lean, so each point carries about one window's spread (~1.4 %); the two flat steps (1.3 to 1.4, 1.9 to 2.0) are inside it. These agree with step 31 (6.03 at 0.5, 8.22 at 1 with its lookahead leans) within 2.5 %.
- **What a percent of perplexity buys falls fourfold over the range:** from 0.5 to 0.8, +1.5 tok/s for +0.7 % (fitted); from 0.8 to 1.1, +1.1 tok/s for +1.2 %; from 1.1 to 1.5, +2.0 tok/s for +2.4 %; from 1.5 to 2, +2.2 tok/s for +4.5 %. So the cheap end is 0.5 (no measurable cost, 6.0 tok/s), the "about 1 %" point is 0.8 (7.5 tok/s, 2.16 times exact), and past about 1.1 every further tok/s costs more than a percent. Free-generation task accuracy is still not measured; perplexity and top-token agreement on three texts are all this says.

## Step 34: an 18th slot, with half the context (2026-11-30)

Step 33's window tried an 18th slot (`results/stripe_window_20261130_052127.json`): it ran out of memory on card 0 at the first token, in the packed decode's staging allocation (`cudaMalloc` of the arena, `ggml_backend_cuda_moe_unpack`), after the cache itself had been allocated. Reading the memory again, step 32's free figures were wrong: `nvidia-smi`'s "used" leaves out 453 MiB a card that the driver reserves (`memory.reserved`; total = reserved + used + free). At the busiest moment at 17 slots card 0 has **615 MiB free**, not 1,064, and card 1 **1,222 MiB**, not 1,666. A slot needs 660 MiB a card (`Meta() expert cache size` 11,876.62 MiB at 18 slots against 11,216.81 at 17), so card 0 is about 45 MiB short while it carries the desktop (622 MiB now: the GNOME remote desktop daemon 260, VS Code's GPU process 88, the shell 88, RustDesk 23 and others).

The context's own KV cache is 200 MiB a card at 8,192 tokens (10 full-attention layers; the sliding-window cache is 37.5 MiB and does not grow with it). At 4,096 tokens it is 100 MiB, enough for the prompt and 256 tokens many times over. `ctx=<tokens>` is a new setting of `stripe_window.py` (`--ctx` of `measure_mimo.py`). Window: 17 and 18 slots at a context of 4,096, exact, in the order A B B A, then the pair at a lean of 0.8 (step 33's "about 1 %" point).

**Registered 2026-11-30 05:26, before the run:** the 18th slot now fits on card 0 by about 55 MiB. Exact text unchanged (the exact path does not depend on which experts are cached). About 1.7 % fewer misses (step 23's simulation) and +1 to +2 % in speed, which is about one window's spread between repeats (~1.4 %), so it may read as level. At a lean of 0.8 a bigger share, +2 to +4 %, because the lean also has one more expert a layer to lean towards. A 19th slot would need 1,320 MiB a card and fits on neither.

### Step 34, result (2026-11-30 05:27–05:38, `results/stripe_window_20261130_052657.json`, VRAM in `results/step34_20261130/step34_vram.csv`; the failed 18-slot try at the full context in `results/stripe_window_20261130_052127.json` and `results/step33_20261130/slots18_vram.csv`)

| arm (format 3, context 4,096) | a token | gen tok/s | misses | slot hits | busiest moment, free MiB (card 0 / card 1) |
|---|---|---|---|---|---|
| 17 slots, exact | 289.48 / 289.20 ms | 3.46 | 118,383 / 118,381 | 37.4 % | 713 / 1,322 |
| **18 slots, exact** | **285.55 / 285.39 ms** | **3.50** | 116,452 / 116,450 | 38.5 % | **52 / 662** |
| 18 slots, lean 0.8 (lookahead lean 0.8) | 135.66 ms | 7.37 | 49,260 | 74.0 % | 46 / 656 |
| 17 slots, lean 0.8 (lookahead lean 0.8) | 136.60 ms | 7.32 | 49,980 | 73.6 % | 707 / 1,322 |

Free memory here is 24,576 MiB less "used" and "reserved", at the busiest half-second sample of each run.

- **The 18th slot fits at a context of 4,096 tokens and is worth +1.4 % exact** (285.5 against 289.3 ms, 3.50 tok/s), from 1.6 % fewer misses; the repeats agree to 0.3 ms and the text is October's. As registered (+1 to +2 %, about 1.7 % fewer misses).
- **Under a lean of 0.8 it is level** (+0.7 %, inside the spread between leaned runs; the lean picks among what is loaded, and one more slot changes its hit rate by 0.4 points). Registered +2 to +4 %: not so. The 17-slot leaned run here (136.6 ms) is 2 % slower than step 33's at the full context (133.9 ms), the usual spread between leaned runs.
- **Card 0 keeps 52 MiB at 18 slots.** Halving the context freed 98–100 MiB a card, as the KV sizes said, and the 18th slot took 660. That is a thin margin: a desktop program that takes more of card 0 before the run starts would stop it, and an 8,192-token context does not fit at 18 slots while the desktop is on card 0. A 19th slot needs 1,320 MiB a card and does not fit on either card even at 4,096 tokens (card 1 has 1,322 at 17 slots; card 0, without the desktop, about 1,335).
- **Found on the way:** each card's memory in use climbs steadily by about 185 MiB (22,846 to 23,034 MiB on card 0) over the 16 s in which the loader pins its 96 GiB RAM cache, and stops when the pinning ends: about 2 MiB of each card for every GiB of pinned host memory, which I take to be the cards' mapping of it (with unified addressing every pinned allocation is mapped). A smaller RAM cache would give some of it back, at a cost in hits far larger than one slot's worth; not pursued.
- So the cards have about 0.6 GB (card 0) and 1.2 GB (card 1) to spare at the standard 17 slots and 8,192 tokens, and an 18th slot is a small exact lever (+1.4 %) that costs half the context. I leave `slots=17` with the full context as the standard; `slots=18@ctx=4096` is there for short exact runs.

## Step 35: is the dip at a lean of 1.7 real? (2026-11-30)

The operator (2026-11-30): "It looks like there is a pretty good dip at 1,7. Can you investigate if this is real with different texts? The dips on an otherwise clean curve are supprising and potentially useful if persistant."

What the dip is made of: step 33 ran 1.1 to 1.9 once on each text, scoring 768 tokens of code, 768 of prose and 512 of MiMo's reasoning. At 1.7 the reasoning text reads +2.45 % between +5.75 at 1.6 and +6.97 at 1.8; code (+7.04) and prose (+4.23) show no dip. So the pooled +4.05 % (the fit says +6.10) rests on one run of one 512-token text, and leaned runs with the guessing paths on move by one to two points between repeats (step 30).

- **The same text again:** leans 1.6, 1.7 and 1.8 on the reasoning text, twice, against its saved exact logits.
- **Three new texts, longer:** C++ written in the last two days (`moe_pack.cpp`, `text_code2.txt`, 8 chunks: 2,048 scored tokens); these notes' steps 28 to 34, written after the old prose text was taken (`text_prose2.txt`, 8 chunks); and a new answer of MiMo's own, generated exact to a question it has not been asked here (Markov-type triples, x² + y² + z² = 3xyz up to 1,000; `text_reasoning2.txt`, 6 chunks). Each gets its own exact base, then leans 1.5, 1.6, 1.7, 1.8 and 1.9, routing lean only, as in step 33. `measure_mimo.py` takes `--prompt-file` for the new question.

**Registered 2026-11-30 07:24, before any of it runs.** I see no mechanism for a dip: the lean is a fixed bonus on the logits of the experts already loaded, and how often it changes the choice should grow smoothly with it. Among 18 leans one sitting 1.6 errors off the curve is what chance gives. I give the dip about 15 % of being real. Expected: (a) the reasoning text's two new runs at 1.7 land near its neighbours (+5 to +7 %), so the first was a low draw; (b) on the new texts 1.7 lies within one error of the mean of 1.6 and 1.8, and the five leans rise, within their errors, as the fit says (+4.5, +5.3, +6.1, +7.0, +8.0 %). I will call the dip real only if 1.7 sits more than two errors below the mean of its neighbours on the new texts AND the reasoning text's repeats are low as well.

**Added 2026-11-30 09:38, after code2's single runs and before any repeat of them:** code2 read +3.54, +4.47, +3.57, +5.09 and +5.37 % at 1.5 to 1.9, a dip at 1.7 of about 1.2 points against its neighbours in one run each, while its mean KL divergence rises steadily (0.062, 0.068, 0.072, 0.079, 0.088). Two more runs of 1.6, 1.7 and 1.8 on code2 (`run_step35b.sh`, after step 36's measurements). Expected: 1.7 lands between its neighbours in both; the dip is real only if both repeats dip as well.

### Step 35, result (2026-11-30 07:25–11:48; `results/lean_quality_reasoning_20261130_072504/`, `…_073147/` (the reasoning text's repeats), `results/mimo_measure_20261130_073841_gen-reasoning2/` (the new answer, 3,399 tokens), `results/lean_quality_reasoning2_20261130_075643/`, `…_code2_20261130_083812/`, `…_prose2_20261130_093414/`, `…_code2_20261130_110430/` and `…_code2_20261130_112624/` (code2's repeats); `dip_check.py`, its tables in `results/dip_check_step35_new_texts.json` and `…_all_texts.json`)

Perplexity change against each text's own exact logits, every run listed (mean ± error of the mean); mean KL divergence beside it. The exact perplexities of the new texts: reasoning2 1.147 (the model's own greedy text), code2 2.346, prose2 7.523.

| text (scored tokens a run) | 1.5 | 1.6 | 1.7 | 1.8 | 1.9 | 1.7 against the mean of 1.6 and 1.8 |
|---|---|---|---|---|---|---|
| reasoning (512) | +4.99 | +5.75 / +5.42 / +3.95 | **+2.45 / +5.97 / +5.43** | +6.97 / +7.35 / +6.06 | +5.65 | −1.30 ± 1.31 points |
| code (768) | +4.96 | +6.15 | +7.04 | +7.72 | +7.37 | +0.11 ± 3.08 |
| prose (768) | +3.82 | +4.61 | +4.23 | +4.81 | +5.78 | −0.48 ± 3.33 |
| reasoning2 (1,536) | +0.78 | +0.97 | +1.43 | +1.25 | +1.22 | +0.32 ± 0.45 |
| code2 (2,048) | +3.54 | +4.47 / +4.26 / +2.64 | **+3.57 / +4.04 / +3.86** | +5.09 / +4.37 / +4.73 | +5.37 | −0.44 ± 0.66 |
| prose2 (2,048) | +6.13 | +7.48 | +9.17 | **+7.27** | +11.75 | +1.79 ± 1.86 |
| **pooled, the three new texts** | | | | | | **+0.14 ± 0.37 points** |
| **pooled, all six** | | | | | | **+0.03 ± 0.35 points** |
| mean KL divergence, code2 | 0.062 | 0.067 | 0.072 | 0.076 | 0.088 | −0.000 ± 0.003 |
| mean KL divergence, pooled over all six | | | | | | +0.001 ± 0.002 |

- **The dip is not real.** On the three new texts 1.7 sits +0.14 ± 0.37 points from the mean of its neighbours, on all six +0.03 ± 0.35. As registered: (a) the reasoning text's two new runs at 1.7 read +5.97 and +5.43 %, between its neighbours, so step 33's +2.45 % was a low draw; (b) on the new texts 1.7 lies within one error of its neighbours' mean on each text. The KL divergence rises smoothly through 1.7 on every text.
- **Single runs dip somewhere on most texts, and the dips move:** code2's first run dipped at 1.7 (+3.57 between +4.47 and +5.09), and its two repeats did not (+4.04 between +4.26 and +4.37; +3.86 between +2.64 and +4.73); prose2 dips at 1.8 instead (+7.27 between +9.17 and +11.75). A run's perplexity change moves by 1 to 3 points between repeats on 512 scored tokens and by about 1 to 2 on 2,048: the guessing paths make a leaned run nondeterministic (step 29), and each run is then one draw of which experts got swapped. A dip in one run says nothing about the lean value.
- **How much a lean costs depends a great deal on the text:** at 1.5 to 1.9 it costs about 1 % on MiMo's own greedy reasoning (reasoning2: the model is sure of every token of its own answer), 4 to 5 % on code, 6 to 12 % on the notes' prose with its tables and figures. The curve of step 33 is the mean over three texts, not a property of every text.
- With the reasoning text's repeats in it, `lean_knee.py` refits the three original texts to 1.66 % × lean^2.43 (step 33: 1.69 × lean^2.42); 1.7 is now +4.90 ± 0.94 % pooled against a fitted +6.03 (1.2 errors under, was 1.6).

## Step 36: winning back what the guessing paths cost (2026-11-30)

The operator (2026-11-30): "See if you can win the guessing paths cost back as well." Step 32 found that with nothing to load, the read-ahead and the upload-ahead cost 36.7 − 31.3 = 5.4 ms a token while guessing nothing. Corrected: the 36.7 ms run was packed and the 31.3 ms one was not; against the packed frozen run (32.7 ms) the guessing paths cost **4.1 ms a token, about 59 µs a layer**, and the packing itself 1.3 ms a token with nothing to decode, which nothing in the loader explains (it does no per-layer work without loads), so it may be the noise of single 8-second runs. The trace below covers both.

What a layer pays for them, from the code: the lookahead in the graph (the next layer's FFN norm on this layer's FFN input, the next layer's router, 6,144 × 384 in f32, so 9.4 MB read on each card since the router is mirrored, an argsort over 384 and a `cont`); a second input to the host's remap op, which the scheduler fetches on its own (wait for both cards, copy to the host; the routing's `cont` and copy come first); and the host's work on the guesses (two more passes under the loader's lock). Every one of these sits between the layer's attention and its expert loads: the host waits for the cards to finish the whole part of the graph before the remap starts.

**Offline first, not registered (2026-11-30 07:45, `hint_variants.py` on step 18's routing log, 935 tokens):** could the lookahead skip its own norm and use this layer's router input as it is (two kernels fewer)? No:

| lookahead of the next layer | its top 8 against the true 8 | read-ahead, first guess a drive load | upload-ahead, first guess used |
|---|---|---|---|
| as built (re-normed with the next layer's weights, raw logits) | 71.4 % | 63.5 % | 84.9 % |
| this layer's router input as it is | 55.3 % | 49.3 % | 66.2 % |
| as built, with the gating function and MiMo's selection bias | 73.9 % | 64.2 % | 85.3 % |

The layers' norm weights differ too much; the norm stays. (The selection bias would add a little precision for two more kernels: not pursued.)

**The first change, `patch_hint_onecopy.py` (`LLAMA_MOE_STREAM_HINT_ONECOPY=1`):** the graph concatenates the routing and the lookahead's top 8 on the cards straight from their views (one kernel in place of two `cont`s) and the remap op takes the one tensor, splits it on the host and runs as before; the expert matmuls read the remapped routing from a view of its first rows. Same routing, same guesses, same loads: exact. Built in `build-hint` beside the others.

**Registered 2026-11-30 07:32, before any run:** with one copy instead of two the frozen run's guessing paths cost about 1 ms a token less (a second sync of both cards and a copy, ~15 µs a layer), so frozen with the guessing paths goes from 36.7 to about 35.7 ms; exact output and the same misses as without it; on the best exact configuration about +0.3 % (1 ms of 290), on a lean of 1 about +0.8 % (1 ms of 125). A trace (`nsys`, CUDA calls and kernels, frozen with and without the guessing paths) will say where the rest of the 5.4 ms goes, before anything more is built.

**The measurements, chained after step 35 (`run_step36.sh`), registered 2026-11-30 07:47:** four traces of 48 frozen tokens on `build-hint` (`nsys profile --trace=cuda --cuda-graph-trace=node`, `measure_mimo.py --wrap`): unpacked without guessing, packed without guessing, packed with the guessing paths, and the same with one copy; their sums of CUDA calls, kernels and copies say where the 4.1 ms (and the 1.3) go. Then one window: the best exact configuration on `build` and on `build-hint` with the switch off (the patch must change nothing when off) and on, A B B A; the four frozen arms in the order A B C D D C B A; a lean of 1 with the lookahead lean of 1, off and on, A B B A. Expected: as registered above for one copy (about −1 ms frozen, exact text and misses); packed and unpacked frozen within 1 % of each other once repeated (the 1.3 ms was noise); `build-hint` with the switch off level with `build`.

### Step 36, first results (2026-11-30 10:39–11:02, `results/stripe_window_20261130_103905.json`; the traces did not import)

The base moved again: the best exact configuration ran at 304 ms a token in this window against 290 this morning, all arms alike, so only arms inside one window are compared.

| arm (format 3, 17 slots) | a token (each run) | mean | against its pair |
|---|---|---|---|
| exact, `build` | 303.92 | | |
| exact, `build-hint`, one copy off | 304.69 / 303.57 | 304.13 | level with `build` |
| exact, `build-hint`, one copy on | 303.58 / 303.76 | 303.67 | −0.46 ms (+0.15 %) |
| frozen, unpacked, no guessing | 32.82 / 32.46 | 32.64 | |
| frozen, packed, no guessing | 32.77 / 32.66 | 32.72 | level with unpacked |
| frozen, packed, guessing paths | 36.49 / 36.20 | 36.35 | +3.63 ms over no guessing |
| frozen, packed, guessing paths, one copy | 35.92 / 35.93 | 35.93 | −0.42 ms |
| lean 1, lookahead lean 1 | 132.24 / 130.78 | 131.51 | |
| lean 1, lookahead lean 1, one copy | 129.59 / 128.37 | 128.98 | −2.53 ms (+2.0 %) |

- **One copy is exact and saves about 0.4 ms a token** where nothing loads (registered about 1 ms): every exact run gave October's text; misses 118,365 to 118,378 with one copy on or off, the spread the upload-ahead always gives (step 23). On the exact configuration +0.15 %, inside the noise; under a lean of 1 both one-copy runs were faster than both without, by 2.5 ms (+2.0 %; leaned runs spread about 1.4 %, so likely but not certain).
- **The packing costs nothing when nothing loads** (32.72 against 32.64 ms): step 32's 1.3 ms was noise of single runs, as registered.
- **The guessing paths cost 3.6 ms a token here** (36.35 against 32.72), of which one copy took back 0.4.

**Registered 11:06, the attribution that replaces the traces, before it runs:** `nsys` 2023.4 (Ubuntu's) has its importer away from where `nsys` looks for it, and run by hand it rejects every trace of these runs, the delayed ones of generation alone too ("wrong event order" within one thread id, which looks like the short-lived threads of the run reusing ids). So the remaining cost is taken apart with switches instead (`patch_hint_diag.py`, `LLAMA_MOE_STREAM_HINT_DIAG`, diagnostic only): frozen with one copy (F2) against F2 whose host ignores the guesses (bit 4), that without the lookahead's norm (bits 1 + 4), and that without the norm and the router product, scores from the lookahead lean's column alone (bits 2 + 4); and frozen without guessing (F0). In the frozen setup none of these changes what is loaded. Order F0 F2 D4 D5 D6 D6 D5 D4 F2 F0, after the code2 repeats. Expected: the host's handling of the guesses about 0.2–0.3 ms a token, the norm 0.2–0.3 ms, the router product with the lean's add 1.2–1.8 ms, and the rest (the argsort, the concatenation, the larger copy) 0.8–1.2 ms.

**Result (11:48–11:56, `results/stripe_window_20261130_114814.json`):** F0 32.01 / 32.94 (32.48), F2 35.90 / 36.14 (36.02), D4 36.06 / 35.44 (35.75), D5 35.59 / 35.57 (35.58), D6 34.67 / 35.05 (34.86) ms a token. So the host's handling of the guesses 0.27 ms (registered 0.2–0.3), the norm 0.17 ms (0.2–0.3), the router product with the lean's add 0.72 ms (registered 1.2–1.8: the 9.4 MB product is cheaper than I thought), and **the rest 2.4 ms** (registered 0.8–1.2). The two F0 runs differ by 0.9 ms, so each piece carries about ±0.4 ms.

**Registered 11:58, the second ablation window, before it runs:** the first left 2.4 ms a token in "the rest" (D6, whose lookahead is a scale, an argsort and the concatenation, against F0), more than a scale, a 384-wide bitonic argsort and a concatenation should take on the cards. Two more bits: 16, no lookahead kernels at all (the concatenation takes the layer's routing twice; with 4); 32, no scale before the argsort (with 2 and 4). Order F0, D20 (16 + 4), D38 (32 + 4 + 2), D6, D6, D38, D20, F0. Expected: D20 within 0.5 ms of F0 (the concatenation and the host's split cost little), the argsort 1 to 2 ms, the scale about 0.3 ms; if instead D20 already holds most of the 2.4 ms, the cost is in what turning the read-ahead on changes outside the lookahead.

**Result (11:58–12:04, `results/stripe_window_20261130_115814.json`):** F0 32.54 / 32.03 (32.29), D20 32.64 / 32.78 (32.71), D38 34.28 / 34.35 (34.32), D6 33.94 / 34.32 (34.13) ms a token. **The argsort is 1.6 ms a token** (D38 against D20), about 22 µs a layer for one 384-wide sort, the largest piece; the concatenation, the larger copy and the host's split together 0.4 ms (D20 against F0, as registered); the scale nothing measurable. All told, of the 3.6 ms: argsort ~1.6, router product with the lean's add ~0.7, concatenation and split ~0.4, host's guess handling ~0.3, norm ~0.2, and one copy has already taken back 0.4 of what two copies cost.

**Registered 12:07, the argsort with its keys in shared memory, before the window:** the second ablation put the lookahead's argsort at about 1.6 ms a token (22 µs a layer for one 384-wide sort on each card). ggml-cuda's bitonic argsort keeps only the indices in shared memory and reads both keys of every compare-exchange from global memory through them, 45 dependent stages for a row padded to 512. `patch_argsort_shared.py` copies the keys into shared memory once and swaps key and index together: the same network on the same values, so the same result bit for bit (`test-backend-ops -o ARGSORT`: 98 of 98 cases equal to the CPU's, widths up to 1,024, both orders; `-o TOP_K` passes), used whenever 8 bytes a padded column fit in shared memory, `GGML_CUDA_ARGSORT_GLOBAL_KEYS=1` for the old kernel. Window, A B B A in pairs (old, new): frozen without guessing, frozen with guessing and one copy, the best exact configuration with one copy, a lean of 1 (lookahead 1) with one copy. Expected: the sort drops to 2–4 µs, so frozen with guessing gains about 1.2–1.4 ms (to about 34.6 ms); frozen without guessing is level if the routing takes the fused MoE top-k kernel, faster by as much again if the leaned routing falls back to the argsort; exact +0.4 % and identical text; a lean of 1 +1 to +2 %.

**Result of the shared-key argsort (12:07–12:27, `results/stripe_window_20261130_120702.json`), and why:** frozen with guessing 36.23 / 35.97 old, 35.63 / 35.80 new (−0.4 ms, inside the noise; registered −1.2 to −1.4); frozen without guessing, exact (298.3 against 298.9 ms) and a lean of 1 (124.7 against 127.7, runs from 122.9 to 130.6) level. Then `argsort_bench.cu` (one 384-wide row on card 1, timed over 2,000 launches and as nodes of a CUDA graph): the bitonic argsort as it was 13.6 µs a launch, 13.0 a graph node; with the keys in shared memory 12.9 / 12.3; a one-warp top 8 (eight warp-wide argmax rounds over the row in registers) 4.3 / 3.7. The sort is bound by its 45 synchronised stages of a 512-thread block, not by its loads: my reading of the kernel was wrong. The shared-key patch is taken out of the tree again (`patch_argsort_shared.py` stays as the record); the routing does not use this argsort (frozen without guessing did not move).

**Registered 12:29, a one-warp top-k for the lookahead (`patch_hint_topk.py`), before the window:** ggml-cuda's `ggml_top_k` gets a one-warp path for k ≤ 32 and rows up to 1,024 wide (largest first, equal values lower index first; `GGML_CUDA_TOP_K_WARP=0` for the old paths; `test-backend-ops -o TOP_K` 533 of 533 equal to the CPU, `-o ARGSORT` as before), and with `LLAMA_MOE_STREAM_HINT_TOPK=1` the lookahead takes `ggml_top_k` in place of argsort and view. Window, all with one copy: frozen without guessing; then pairs off/on A B B A for frozen with guessing, the best exact configuration and a lean of 1 (lookahead 1). Expected: frozen with guessing −0.6 to −1.2 ms (the sort's ~13 µs a layer down to ~4); exact text unchanged and +0.2 to +0.4 %; a lean of 1 +0.5 to +1 %, likely inside its spread.

**Result of the top-k (12:29–12:48, `results/stripe_window_20261130_122944.json`):** frozen with guessing 35.29 / 35.92 argsort, 35.19 / 35.67 top-k (−0.2 ms); exact 298.76 / 297.52 against 299.24 / 295.56 (level); a lean of 1 122.85 / 130.10 against 128.31 / 126.65 (level, spread 7 ms). A sort three times faster on the card changes nothing measurable: the 1.6 ms the ablation gave "the argsort" is not the sort's own time on the card. The switch stays (exact, harmless), but it is not a gain.

**What the host spends, counted (12:52–12:57, `patch_meta_timing.py`, `GGML_META_TIMING=1`, frozen runs of 256 tokens, `results/mimo_measure_20261130_125*_timing-*`), not registered:** the two-card backend rebuilt its per-card subgraphs on every one of its 24,080 calls (about 70 a token: the backend remembers one graph id and every split has its own), 465 ms in all, **1.35 ms a token**; the CUDA backend ran 99.3 % of its 144,304 calls as captured graphs (my worry that the splits shared captured graphs was wrong) but, the per-card subgraphs getting new ids at each rebuild, compared every node's properties every time, **0.51 ms a token**. With the guessing paths these grow by only about 0.3 ms a token in all: the rest of their 3.2 ms is the lookahead's kernels on the cards, on the serial path before the routing goes to the host.

**`patch_meta_graph_cache.py` (`GGML_META_GRAPH_CACHE=1`):** every split keeps its per-card subgraphs in graph objects of its own, by its id; a call with a known id puts them back instead of rebuilding, and the kept objects keep their ids, so the CUDA backend reuses its captured graphs without comparing. First run, frozen without guessing: rebuilds 24,080 → 210, their time 465 → 20 ms, the property checks 176 → 10 ms, the text the same, 31.97 → 30.61 ms a token.

**Registered 12:55, the window for all of step 36 together, before it runs:** in pairs, A B B A, every arm on `build-hint`: frozen without guessing, the cache off and on; and with everything off against one copy + top-k + cache on: frozen with guessing, the best exact configuration, a lean of 1 (lookahead 1) and a lean of 0.5 (lookahead 0.5). Expected: the cache alone −1.4 to −1.9 ms a token wherever it runs, every exact text October's; all together frozen with guessing about −2.2 ms (36.1 → 33.9), exact −2 to −3 ms (+0.7 to +1 %), a lean of 1 −2 to −4 ms (+2 to +3 %), a lean of 0.5 about the same in ms (+1.5 to +2 %).

### Step 36, result (2026-11-30 12:56–13:23, `results/stripe_window_20261130_125557.json`; `build/` rebuilt with the three changes and checked in `results/stripe_window_20261130_132332.json`)

| arm (format 3, 17 slots, `build-hint`) | everything off (each run) | on (each run) | change |
|---|---|---|---|
| frozen without guessing, the graph cache alone | 31.01 / 32.08 ms (31.55) | 30.75 / 30.54 (30.65) | **−0.90 ms** |
| frozen with the guessing paths; one copy + top-k + cache | 35.61 / 35.98 (35.80) | 33.23 / 33.26 (33.25) | **−2.55 ms** |
| the best exact configuration | 298.78 / 298.38 (298.58) | 298.73 / 297.70 (298.22) | −0.36 ms (+0.1 %), level |
| a lean of 1 (lookahead 1) | 126.90 / 124.95 (125.93) | 122.02 / 124.87 (123.45) | −2.5 ms (+2.0 %) |
| a lean of 0.5 (lookahead 0.5) | 177.87 / 174.84 (176.36) | 173.22 / 169.52 (171.37) | −5.0 ms (+2.9 %) |

- **Every exact run gave October's text,** with the changes on and off, on `build-hint` and on the rebuilt `build/`; misses 118,371 to 118,375 (the upload-ahead's usual spread). Frozen texts are the same arm for arm.
- **Of what the guessing paths cost where nothing loads, about 60 % is won back:** in this window they cost 35.80 − 31.55 = 4.25 ms a token with everything off; with the three changes frozen-with-guessing is 33.25 ms, 1.7 ms above frozen-without-guessing as it was. In parts: one copy about 0.4 ms, the top-k about 0.2 (not significant), and the graph cache about 0.9 ms on every token plus about 1 ms more where the lookahead's nodes are (their rebuild and checks). Registered: frozen with guessing −2.2 ms; got −2.55.
- **The exact configuration does not move** (registered +0.7 to +1 %, wrong): there the cards' links are the wall (step 20), and host time saved between layers only lengthens the wait for the next layer's loads. **Leaned runs gain 2–3 %** (+2.0 % at 1, +2.9 % at 0.5), both runs with the changes faster than both without in each pair; leaned runs spread 1.5–3 %, so the size is uncertain but the sign is consistent with step 36's first window (+2.0 % for one copy alone at 1).
- **What is left of the guessing paths' cost is the lookahead's work on the cards** (its norm, the 9.4 MB router product, the top-k, the concatenation), on the serial path between a layer's attention and the moment its routing reaches the host. Taking it off that path would need the lookahead to run on its own stream while the routing goes to the host, which the scheduler cannot express; a lower-precision copy of the next layers' routers would need VRAM the cards do not have (about 170 MB a card in Q8_0) for at most 0.3–0.5 ms.
- **For use:** `…@pf=2@ua=1@pack=3@onecopy=1@topk=1@gcache=1` (the three new `stripe_window.py` settings; `LLAMA_MOE_STREAM_HINT_ONECOPY`, `LLAMA_MOE_STREAM_HINT_TOPK`, `GGML_META_GRAPH_CACHE`). `build/` now carries the three patches (each off unless set) and not the diagnostic ones (`patch_hint_diag.py`, `patch_meta_timing.py`), nor the shared-key argsort (`patch_argsort_shared.py`, no gain); `build-hint` keeps the diagnostic build of this step.
- On the way: `nsys` 2023.4 (Ubuntu's package) leaves its importer where `nsys` does not look (`/usr/lib/nsight-systems/host-linux-x64/QdstrmImporter`), and run by hand it rejected every trace of these runs; `argsort_bench.cu` and the counters replaced it.

## Step 37: a slot for the guess, and DFlash under a lean (2026-11-30)

The operator (2026-11-30), after the reads were found to be four to five times faster than the uploads under a lean, and that nothing sets a slot aside for the upload-ahead's guess: "Test the natural varient. Also, It might be worth checking if dflash is still negative at lean 1.0 given some asymmetry to play with."

**The guess slot (`patch_guess_slot.py`, `LLAMA_MOE_STREAM_GUESS_SLOT=1`, `stripe_window.py` `gslot=1`).** One slot of every layer takes only the upload-ahead's guess (one a layer); demand loads never evict it; when the routing uses the guess slot's expert, that slot joins the cache and the cache's least hot slot not in use becomes the guess slot (its expert stays until the next guess replaces it). With 18 slots the cache keeps 17 that guessing never touches. Exact; the CPU gate (OLMoE, `results/gate_20261130_guess_slot/`) gives the same text with it on and off at `-ub 512` (the multi-pass prompt) and at `-ub 2`.

**Registered 14:18, the guess slot's window, before it runs:** all arms at a context of 4,096 (step 34: the only way an 18th slot fits), format 3, read-ahead, upload-ahead, `onecopy=1@topk=1@gcache=1`; 17 slots, 18 slots, 18 with the guess slot; exact in the order A B C C B A, then the same at a lean of 1 (lookahead 1). Expected: 18 slots +1.4 % exact over 17 (step 34); the guess slot between them, within 0.5 % of 18 plain, because only a wrong guess (about 9 %) costs a cached expert while the guess slot takes a slot out of what demand loads may use; under a lean of 1 all three level within the spread.

**DFlash at a lean of 1 (`measure_spec.py`, now with `--env` for every arm and 17-slot arms; the drafter on the CPU, as in step 14, since its 4.9 GB do not fit on the cards).** Every arm at a routing lean of 1 and lookahead lean of 1, with the packing, read-ahead, upload-ahead and the three step-36 switches, 17 slots, 256 tokens: base (`-ub 1`, no drafter), `-ub 2` without a drafter, DFlash drafting at most 1 token and at most 3 (verified two tokens a pass), DFlash 1 again, base again.

**Registered 14:18, before it runs:** under the lean a pass of two tokens should cost less than the 1.95 times a one-token pass that step 14 measured exact, because about 40 ms of a 125 ms token is fixed and shared and leaned routings overlap more; I expect 1.5 to 1.7 times. But a drafting step costs about 50 ms on the CPU (step 14), 40 % of a leaned token, and acceptance should be at or a little under step 14's 85 % (the leaned target is not the model the drafter learned). At 1.6 times, 50 ms and 80 %: (1.6 × 125 + 50) / 1.8 ≈ 139 ms a token against 125. **So still negative: −5 to −15 % at one drafted token, worse at three.** It would pay only if two tokens cost less than about 1.35 times one.

**Added 14:40, after the guess slot's window and before running it:** under a lean of 1 the 18th slot gave +6.6 % (misses −6.3 %), where step 34 found it level at a lean of 0.8 (misses −1.4 %, one pair). A repeat at 0.8 (lookahead 0.8), 17, 18 and 18 with the guess slot, A B C C B A, after the DFlash window, says whether the value of a slot grows that fast between 0.8 and 1 or step 34's pair was off. Expected: between the two, about +3 to +4 % for the 18th slot at 0.8.

### Step 37, results (2026-11-30 14:18–14:56; the guess slot `results/stripe_window_20261130_141830.json` and at 0.8 `…_144752.json`; DFlash `results/spec_window_20261130_143919.json`)

**The guess slot**, context 4,096, format 3, read-ahead, upload-ahead and the three step-36 switches in every arm; ms a token (each run), misses:

| | 17 slots | 18 slots | 18, guess slot | 18 over 17 | guess slot over 18 |
|---|---|---|---|---|---|
| exact | 289.67 / 289.85; 118,378 | 285.77 / 285.49; 116,450 | 285.99 / 285.95; 115,895 | +1.45 % | level (−0.1 %) |
| lean 0.8 (lookahead 0.8) | 133.85 / 135.42; 49,518 | 132.27 / 129.93; 47,949 | 129.64 / 129.44; 46,706 | +2.7 % | +1.2 % |
| lean 1 (lookahead 1) | 124.49 / 123.96; 43,917 | 117.00 / 116.18; 41,138 | 115.85 / 115.83; 39,930 | +6.6 % | +0.65 % |

- **Exact, the guess slot is level with a plain 18th slot,** as registered (within 0.5 %); 0.5 % fewer misses, every text October's. **Under a lean it is a little faster: +1.2 % at 0.8, +0.65 % at 1** (registered level), with 2.6–2.9 % fewer misses than a plain 18th slot. A wrong guess no longer costs a cached expert, and a demoted expert left in the guess slot gets a second chance when it is asked for again (a third of the guess slot's "uses" at a lean of 1).
- **Leaned runs with the guess slot came out the same twice,** text and misses to the unit, at both leans; plain 18-slot leaned runs did not. The upload-ahead's guess no longer competes with the demand loads for a victim, which is how an in-flight guess made leaned runs nondeterministic (step 29). Two repeats each, so "reproducible" is what was seen, not a guarantee.
- **The 18th slot is worth more the stronger the lean:** +1.45 % exact, +2.7 % at 0.8, +6.6 % at 1 (misses −1.6, −3.2, −6.3 %). The lean favours whatever is in the slots, so each slot captures more of the routing. Step 34's one pair at 0.8 (+0.7 %) was low; registered for that repeat +3 to +4 %, got +2.7 (plain) and +3.9 (with the guess slot). The 18th slot still needs the context at 4,096 tokens (card 0 keeps 52 MiB).
- **Fastest leaned configuration so far:** `…@ctx=4096@slots=18@gslot=1@lean=1@lalean=1`, 115.8 ms a token (8.63 tok/s) in this window against 124.2 ms (8.05) at 17 slots with an 8,192-token context.

**DFlash at a lean of 1** (17 slots, the drafter on the CPU, every arm with the lean, packing, read-ahead, upload-ahead and the step-36 switches):

| arm | gen tok/s | ms a token | drafted / accepted | target passes in generation | misses |
|---|---|---|---|---|---|
| base | 8.663 / 8.186 | 115.4 / 122.2 | — | 256 | 41,564 / 43,705 |
| `-ub 2`, no drafter | 8.395 | 119.1 | — | 255 | 42,142 |
| DFlash, 1 drafted token | 6.354 / 6.251 | 157.4 / 160.0 | 141 / 114 (81 %), 145 / 109 (75 %) | 142 / 147 | 47,238 / 47,655 |
| DFlash, up to 3 | 5.791 | 172.7 | 248 / 171 (88 / 66 / 52 % by position) | 168 | 54,789 |

- **Still negative, and more so than exact: −25 % at one drafted token, −31 % at three** (registered −5 to −15 %; step 14 exact −10.9 %).
- **Two tokens still cost about twice one under the lean.** Of DFlash-1's 40.1 s, the drafter took 7.75 s (55 ms a draft on the CPU); the other 32.4 s over 142 passes is 228 ms a pass, 1.92 times a one-token pass (119 ms), against 1.95 exact (step 14). I had expected 1.5–1.7. The lean cuts how many experts a token loads, not how different two tokens' experts are: they barely overlap, and every one of them must cross the links. Misses rise 11 % (wrong drafts verified in full).
- **No drafter could pay here:** at 1.92 and 1.81 tokens landed a step, even a free drafter gives 126 ms a token (−6 %), and a free drafter that is never wrong at most +4 %. And the drafting step, 55 ms on the CPU, is now 46 % of a token, against 13 % exact.

## Step 38: the prompt read hot, in a follow-up question (2026-11-30)

The operator (2026-11-30), after the 8.42 tok/s configuration (step 37's DFlash base: a lean of 1, 17 slots, 8,192 tokens, `-ub 1`) was found to read its 89-token prompt at 7.30 tok/s, cold: "Can you test the read speed hot? Perhaps during a follow up question?"

`measure_followup.py`: one `llama-server` per arm, a conversation of three turns: the reference question (256 tokens of answer), then two follow-up questions of about 300 tokens each (`results/followup_texts/`: a second grain of the same vein; a mixed vein of several phases), each with the conversation before it and `cache_prompt` on, 32 tokens of answer each. The server reports each turn's tokens read (not reused from its KV cache), their time and rate. Arms, all with the step-36 configuration (packing, read-ahead, upload-ahead, one copy, top-k, graph cache) at 17 slots: a lean of 1 (lookahead 1) at `-ub 1` and at `-ub 2`, exact at `-ub 1` and at `-ub 2`.

**Registered 15:54, before it runs:** hot, a prompt token at `-ub 1` takes the same path as a generated one, so the follow-ups read at about the generation rate: 8.0–8.6 tok/s at a lean of 1, 3.4–3.5 exact. Two tokens a pass cost a little under twice one (step 37: 1.72 for the cold prompt, 1.92 for drafts), so `-ub 2` reads about 10–15 % faster: 9.0–10 tok/s leaned, 3.5–3.8 exact. The new questions bring experts the first turn did not use, so some drive reads come back; the rates may sit a few percent under these.

### Step 38, result (2026-11-30 15:54–16:12, `results/followup_window_20261130_155416.json`)

Tokens read a second (the turn's new prompt tokens; the server reused 344 and 711 tokens of the conversation from its KV cache on the two follow-ups):

| arm | first prompt, cold (89 tokens) | follow-up 1, hot (336) | follow-up 2, hot (368) | generation, first turn | generation after the follow-ups |
|---|---|---|---|---|---|
| **lean 1, `-ub 1`** (the 8.42 tok/s configuration) | 7.29 | **7.82** | **8.30** | 8.33 | 7.23 / 6.83 |
| lean 1, `-ub 2` | 8.35 | 8.13 | 8.57 | 8.16 | 7.07 / 6.72 |
| exact, `-ub 1` | 3.48 | 3.28 | 3.31 | 3.44 | 3.23 / 3.15 |
| exact, `-ub 2` | 3.60 | 3.30 | 3.29 | 3.37 | 3.13 / 3.14 |

- **Hot, the leaned configuration reads a follow-up at 7.8–8.3 tok/s, about its generation rate,** as registered for `-ub 1` (8.0–8.6, the first follow-up a little under). Against the cold first prompt (7.29) that is 7–14 % faster. Exact reads hot at 3.3 tok/s, a little *under* its cold 3.48 (registered 3.4–3.5).
- **Hot buys little because reads were never the limit.** Over each conversation the RAM cache served 86 % of the leaned arm's loads (68 % exact), but every expert a token needs must still be uploaded to the cards, and a new question brings experts the first turn did not use. The generation after the follow-ups also slowed (7.2 and 6.8 against 8.3 leaned; 3.2 against 3.4 exact): new subject matter and a context of 700–1,100 tokens instead of 89–345; these runs do not separate the two.
- **Two tokens a pass barely help a hot read: +4 % and +3 % leaned, nothing exact** (registered +10–15 %). Read in pairs, two tokens' experts have to be resident at once: the leaned arm's slot hit rate fell from 76.9 to 71.0 % and a load's upload took 2.33 ms instead of 1.46 as two tokens' loads queued together, so the shared fixed cost per pass is eaten by the extra loads. Only the cold first prompt gained from pairs (+15 % leaned), where many of the loads are needed by both tokens anyway.

## Step 39: reading the prompt in batches, in waves that skip (2026-11-30)

The operator (2026-11-30), on whether any optimization could target reading alone: "Let's try it." The proposal: read a prompt in large micro-batches, each expert loaded once a batch and applied to every token routed to it. A 300-token follow-up touches essentially every expert of a layer, so it would cost one sweep of the experts (about 480 GB packed) instead of five loads a token a layer.

**What blocked it.** The streaming patch already has a multi-pass path for a micro-batch that touches more experts than the cache holds: waves of `cap` experts, every other (token, expert) pair parked on a resident slot (a distinct one a token row, which Metal needs), the whole batch's expert GEMMs computed in every wave and the parked pairs multiplied by a zero mask. It needs `n_slots ≥ 3 × n_expert_used` = 24 (17 fit), and computes the whole batch about 48 times a layer at 512 tokens.

**`patch_skip_waves.py` (`LLAMA_MOE_STREAM_SKIP_WAVES=1`, CUDA; `stripe_window.py` `ub=512@skipw=1`, `measure_mimo.py --ub`):** the loader writes slot −1 for a wave's pairs that belong to other waves (no parking), so a wave holds `n_slots/2` experts with the other half taking the next wave's preload: 8 at 16 or 17 slots; the graph flags the wave's expert GEMMs (`op_params[0]` of the MUL_MAT_ID: 1 = ids may be −1, 2 = and zero the output first) and drops the mask; ggml-cuda zeroes a flagged output, zeroes the id lists MMQ's grouping kernel fills (a −1 pair is never matched, falls before expert 0's range and is computed by no expert; its list entries must not point outside the batch when the input is quantized), and the two MMVQ kernels (micro-batches of 3–8 tokens) return early on −1.

**The gate (OLMoE on one card, `results/gate_20261130_skip_waves/`):** logits over four chunks of 512 tokens, each one micro-batch, against OLMoE without streaming (`llama-perplexity --kl-divergence`). With 512-token micro-batches the new path gives logits identical to no streaming (mean KL divergence 0, the largest 6 × 10⁻⁵, the top token the same everywhere) at 12, 14, 15, 17, 20, 24 and 32 slots, as do the old parking path at 24 and streaming without waves at 64; micro-batches of 4 (the MMVQ path) at 16 slots likewise against no streaming at 4. At 16 and 18 slots, and at 64- and 128-token micro-batches, both the new path and the old parking one sit at a mean KL divergence of 0.006–0.0075 (median 0.0024–0.0025, top token the same on 96 %). That is exactly what reordered sums do on OLMoE: no streaming at micro-batches of 128, 32 and 512 against no streaming at 64 gives 0.0073–0.0079 (median 0.0024–0.0029, 95.7–96.9 %). MMQ's summation order follows the GEMM's shape (how many experts the matrix holds, how many columns each gets), and a last-bit difference flips an expert for a token and spreads through attention. So: identical where the GEMM's shape allows, within reordering everywhere else. (A test with the mask put back changed nothing; the switch was first parsed only when chunked reads were configured, fixed.)

**MiMo, a smoke run** (16 slots: a 512-token micro-batch needs a 355 MiB compute buffer a card plus the GEMMs' working memory, and RustDesk now holds 318 MiB of card 0; 17 slots ran out of memory): the 89-token prompt, cold, in one micro-batch of 48 waves a layer (26 with experts, the prompt touching about 204 of a layer's 384 experts), read at **5.46 tok/s exact** against 3.48 cold at one token a pass (step 38); a sensible answer; card 0 keeps 433 MiB at its busiest.

**Registered 17:20, the follow-up window, before it runs** (`measure_followup.py`, step 38's three-turn conversation; arms `exact_ub512w` and `lean1_ub512w`: 16 slots, `-ub 512`, skipping waves; and in the same window `exact_ub1_16`, `lean1_ub1` for reference): a follow-up of 336 or 368 new tokens touches almost every expert of a layer, about 26,000 loads in all, which at the smoke run's rate (about 850 loads a second, 16 GB/s) is about 30 s: **about 11–12 tok/s exact** against 3.3 at one token a pass, and about the same leaned (the lean narrows what a batch touches only a little); the cold first prompt about 5.5 tok/s in both; generation unchanged by the batching (one token a pass), a little slower at 16 slots.

### Step 39, result (2026-11-30 17:20–17:36, `results/followup_window_20261130_172011.json`)

Tokens read a second, step 38's three-turn conversation (the two follow-ups 336 and 368 new tokens, read hot):

| arm | first prompt, cold (89) | follow-up 1 (336) | follow-up 2 (368) | generation, first turn | after the follow-ups |
|---|---|---|---|---|---|
| **exact, 512-token batches in waves, 16 slots** | 5.27 | **10.33** | **10.43** | 3.18 | 3.08 / 2.97 |
| exact, one token a pass, 16 slots | 3.26 | 3.09 | 3.12 | 3.24 | 3.03 / 2.96 |
| **lean 1, 512-token batches in waves, 16 slots** | 6.60 | **11.98** | **12.10** | 7.74 | 6.13 / 6.38 |
| lean 1, one token a pass, 17 slots | 7.00 | 7.43 | 7.91 | 7.99 | 6.74 / 6.43 |

- **Exact, a follow-up is read 3.3 times as fast: 10.3–10.4 tok/s against 3.1** (registered 11–12; a little under), and the cold first prompt 1.6 times (5.27 against 3.26). The batch reads each expert of a layer once: over the conversation 175,692 loads against 411,657 one token a pass. Generation is unchanged (3.08 / 2.97 against 3.03 / 2.96): it still runs one token a pass. **This is the first lever of these notes that speeds the reading and leaves the generation as it was.**
- **Leaned, follow-ups read 1.5 times as fast: 12.0–12.1 against 7.4–7.9** (registered about the same as exact: got a little more), but the short cold prompt is slower in a batch (6.60 against 7.00): 89 tokens touch only about half a layer's experts, and one token a pass under the lean loads fewer than half of that. Batched reading pays from somewhere above 100 tokens leaned, from the first prompt on exact.
- **What bounds it now:** a 336-token follow-up runs about 3,260 waves (48 a layer, eight experts each); 32.5 s is about 10 ms a wave, about 150 MB of experts in 10 ms, some 15 GB/s, against the stripe's 17.9 GB/s with O_DIRECT. The waves' stall was 19.4 s of the 85 s of reading in that arm. **So the batched read is bound by the drives**, which makes read-side levers count for reading only: a fourth stripe member, reading further ahead than one wave (the whole layer's plan is known at its first wave), or not letting the sweep evict the RAM cache's working set (RAM served 46 % of the batched arm's loads against 68 % one token a pass; the sweep pushes out the experts generation reuses).
- Batched reading needs 16 slots (17 ran out of memory with a 355 MiB compute buffer and RustDesk holding 318 MiB of card 0), costing generation about 1.6 % exact. All arms exact where marked; every leaned arm is not.

## Step 40: is the chipset's link (DMI) the limit, and would a fourth drive help? (2026-11-30)

The operator (2026-11-30): "There is only one more slot for a drive and checking the motherboard specs I believe that it has a separate x4 pcie lane. However, I am concerned that the 3 drives are already saturating the DMI 4.0 link and an additional drive will just throttle under pressure. Can you check my theory?"

**Where the drives sit** (sysfs; EVGA Z790 Classified, i9-13900KF): the CPU's 16 Gen 5 lanes feed the two cards (x8 each) and its separate x4 feeds `nvme1` (4 TB, stripe member `nvme1n1p1`); `nvme0` (2 TB, the boot drive, member `nvme0n1p5`) and `nvme2` (4 TB, member `nvme2n1p1`) hang off chipset root ports `00:1a.0` and `00:1b.0`, behind DMI 4.0 x8 (16 GT/s × 8, 15.75 GB/s raw a direction), which also carries the 10G and 2.5G Ethernet, Thunderbolt, SATA and USB. Every drive links at Gen 4 x4. So two of the three members are behind DMI, not three. By EVGA's spec the board's M.2 sockets are three Gen 4 x4 (all in use) and its last free slot is a PCIe 4.0 x4 **through the PCH**: a fourth drive there (on an adapter) would sit behind DMI too.

**Measured** (fio, O_DIRECT random reads, 32 in flight a drive, 20 s, on files already on each drive; for the CPU drive a 48 GB file on its empty partition, removed after; `results/dmi_20261130/`), GB/s:

| | 128 KiB reads | 1 MiB reads |
|---|---|---|
| `nvme1` alone (CPU) | 6.92 | |
| `nvme0` alone (chipset) | 6.57 | 6.96 |
| `nvme2` alone (chipset) | 6.81 | 6.97 |
| **both chipset drives at once** | **13.39** (the sum) | **13.93** (the sum) |
| CPU drive + `nvme0` | 13.48 (the sum) | |
| all three at once | 20.30 (the sum) | 20.90 |
| the stripe (`md127`) | 16.63 | 19.87 |

- **The theory, half right.** The two drives behind DMI do not saturate it today: together they read exactly the sum of what each reads alone, 13.9 GB/s at 1 MiB. But that is already about 88 % of DMI's raw 15.75 GB/s, and with the packets' overhead (256-byte payloads) the practical ceiling is about 14.4 GB/s, so they use about 97 % of what DMI can carry. **A fourth drive in the PCH slot would throttle as feared:** three chipset drives would want about 21 GB/s through a ~14.4 GB/s link, so the fourth would add at most about 0.5 GB/s to the stripe. Not worth buying for. (My estimate of the ceiling from the spec, not measured: nothing else fast enough sits behind the chipset to probe it.)
- **Found on the way, a free read-side lever:** the stripe reads 16.6 GB/s with the loader's 128 KiB requests but 19.2–19.9 GB/s with 512 KiB–1 MiB requests, the drives' sum. Step 12 picked 128 KiB for one-token generation, where a layer's few loads favour small chunks; the batched read of step 39 is bound by bandwidth, so larger chunks for its loads should be worth up to ~19 %. (A single fio job spreading 32 reads over both chipset drives' files read only 7.8 GB/s at 1 MiB, an artefact of that layout; with a job group a drive it is the 13.93 above.)

## Step 41: the batched read's reads, then DFlash again (2026-11-30)

The operator (2026-11-30): "with this fairly considerable improvement in prompt read over generation, I would like to check dflash again after you tweak the read further ahead and protected ram cache routes."

**`patch_wave_reads.py`** (for the loads of waves only: a slot a wave reserves is marked and its worker reads the mark): `LLAMA_MOE_STREAM_WAVE_CHUNK_KB` (the waves' chunk size, packed experts; step 40: the stripe reads 19.9 GB/s at 1 MiB against 16.6 at 128 KiB), `LLAMA_MOE_STREAM_WAVE_AHEAD=<waves>` (when wave w is staged, the experts of wave w+1+n are queued for the read-ahead threads, into the read-ahead pool at low priority; the layer's whole plan is known at its first wave), `LLAMA_MOE_STREAM_WAVE_NOCACHE=1` (a wave's load takes a RAM slot only if its expert is held already, without refreshing it or moving a read-ahead into the cache proper; otherwise it reads through the worker's staging). Exact by construction; OLMoE on one card with all three (1 MiB, 4 waves ahead, no cache) gives logits identical to no streaming at 17 slots (mean KL divergence 0, largest 6 × 10⁻⁵), and its read-ahead was 2,968 experts, every one used.

**Registered 18:17, the window, before it runs** (`measure_followup.py`, step 38's conversation, 16 slots, `-ub 512`, skipping waves; arms: plain (step 39), + 1 MiB chunks, + 4 waves ahead, + no cache; and all three at a lean of 1): 1 MiB chunks +10 to +15 % on the follow-ups' reading (the stripe's +19 %, diluted by RAM hits and uploads); reading 4 waves ahead +5 to +10 % more; keeping out of the cache changes the reading little but keeps more of the RAM cache for generation: the RAM share over the conversation back up from 46 % towards 60 %, and generation after the follow-ups +2 to +5 %. Together about 12–13 tok/s exact on a follow-up (step 39: 10.4).

### Step 41, first result: the read changes do not pay, and why (2026-11-30 18:17–18:35, `results/followup_window_20261130_181737.json`)

| arm (16 slots, `-ub 512`, skipping waves, exact unless leaned) | follow-ups (336 / 368 tokens), tok/s | RAM share of loads | read / upload a load | waves' stall |
|---|---|---|---|---|
| plain (step 39) | 10.61 / 10.65 | 46 % | 2.06 / 1.87 ms | 19.9 s |
| + 1 MiB chunks | 10.41 / 10.33 | 46 % | 2.05 / 2.00 ms | 19.3 s |
| + reading 4 waves ahead | 10.19 / 10.65 | 72 % | 0.83 / 2.77 ms | 12.0 s |
| + keeping out of the RAM cache | 10.28 / 10.75 | 77 % | 0.74 / 2.83 ms | 10.7 s |
| all three, lean 1 | 11.96 / 12.46 | 92 % | 0.38 / 3.05 ms | 6.6 s |

- **None of the three speeds the reading** (registered +15 to +25 % together). The read-ahead does what it was built for (RAM share 46 → 72–77 %, a read 2.06 → 0.74–0.83 ms, the waves' stall 19.9 → 10.7 s), yet the follow-ups take as long: the time moved into the uploads (1.87 → 2.8 ms a load) and between the waves. **My step-39 reading that the batched read is bound by the drives was wrong.**
- **What fills a wave:** the two-card backend all-reduces every node whose result is a partial sum, unless the MoE tail it knows follows (weights, views, adds). Under the tensor split each card computes half of every expert's down projection, so each wave's down output [6,144 × 8 × 336] f32, 66 MB and mostly zeros, was all-reduced as it came out: about 3,300 times a follow-up, some 215 GB between the cards, over the links the uploads use. That explains both the time between waves and the uploads slowing as the reads got faster.

**`patch_wave_sumk.py` (`LLAMA_MOE_STREAM_WAVE_SUMK=1`):** every wave builds the known tail itself and adds its [n_embd, n_tokens] sum into the layer's output, so the all-reduce is an eighth of the size (8.3 MB at 336 tokens). Exact up to the order of float additions (a pair's terms are now added wave by wave): OLMoE on one card gives a mean KL divergence of 0.0063–0.0067 against no streaming, inside what reordered sums give (0.0073–0.0079; step 39).

**Registered 18:39, before it runs:** the cross-card traffic falls from ~215 to ~27 GB a follow-up; if it cost ~8–9 s of a follow-up's ~32 s, the follow-ups read at about 13–15 tok/s exact; with the read changes on as well a little more, since the uploads then have the links; leaned about 15–17.

### Step 41, result: the per-wave sum (2026-11-30 18:39–18:51, `results/followup_window_20261130_183903.json`)

| arm (16 slots, `-ub 512`, skipping waves) | first prompt, cold (89) | follow-ups, hot (336 / 368) | RAM share | waves' stall |
|---|---|---|---|---|
| exact, the three read changes, no per-wave sum (reference) | 5.3 | 10.66 / 11.09 | 77 % | 10.9 s |
| **exact, per-wave sum** | 6.06 | **15.54 / 17.15** | 47 % | 40.9 s |
| **exact, per-wave sum + the three read changes** | 6.54 | **16.40 / 17.95** | 77 % | 21.4 s |
| **lean 1, per-wave sum + the three read changes** | 9.16 | **23.57 / 25.68** | 91 % | 13.6 s |

- **The cross-card traffic was the cost: the follow-ups read 54–62 % faster exact (16.4 / 18.0 against 10.7 / 11.1) and twice as fast leaned (23.6 / 25.7 against 12.0 / 12.5).** Registered 13–15 exact, 15–17 leaned: more than I expected. Against reading one token a pass (step 39: 3.1 exact, 7.9 leaned) a follow-up is now read 5.5 times as fast exact and 3.2 times leaned, with generation unchanged.
- **The read changes count again now:** with the all-reduce out of the way the waves wait for their loads (the stall 40.9 s without them), and reading ahead halves that wait (21.4 s) for +5 % on the follow-ups. So the batched read is bound by its loads once more, and read-side levers apply to it.

**DFlash with batched verification (`measure_spec.py`: arms `dflash3_w17`, `dflash7_w17`, a draft verified in one pass of 4 or 8 tokens in skipping waves; every arm with the step-36 switches, skipping waves, the per-wave sum and the three read changes; 17 slots, the drafter on the CPU): base (`-ub 1`), DFlash 1 (two tokens a pass, no waves), DFlash 3 and 7 in waves; exact, then at a lean of 1. Registered 18:51, before it runs:** still negative. Batching pays when a batch touches most of a layer's experts (a hundred tokens or more); a draft of 3–7 tokens barely overlaps (four tokens touch about 3.7 tokens' worth), each pass adds 4–8 waves a layer of round trips, and the drafter still takes ~55 ms a step on the CPU. **DFlash 3 in waves −10 to −20 % against base, DFlash 7 worse, exact and leaned alike.**

### Step 41, result: DFlash with batched verification (2026-11-30 18:51–19:10, `results/spec_window_20261130_185133.json` exact, `…_190330.json` lean 1)

| arm (17 slots, drafter on the CPU) | exact tok/s | against base | lean 1 tok/s | against base | verification a step, × a one-token pass (exact / lean) | accepted by position (exact) |
|---|---|---|---|---|---|---|
| base (`-ub 1`) | 3.447 | | 8.189 | | | |
| DFlash 1 (two tokens a pass) | 2.887 | −16 % | 6.054 | −26 % | 2.01 / 1.95 | 85 % |
| DFlash 3, one pass of 4 in waves | 2.157 | −37 % | 4.614 | −44 % | 4.09 / 4.03 | 77 / 47 / 43 % |
| DFlash 7, one pass of 8 in waves | 1.424 | −59 % | 2.932 | −64 % | 7.66 / 9.36 | 80 / 46 / 33 / 23 / 19 / 14 / 12 % |

- **Still negative everywhere, and more than registered** (−10 to −20 % for DFlash 3: got −37 / −44 %). **Verifying a draft in one batched pass saves nothing: four tokens cost 4.0–4.1 one-token passes, eight cost 7.7 (exact) and 9.4 (leaned)**, the waves' round trips eating what sharing a pass would save. A batch is cheap a token only when it touches most of a layer's experts, which takes a hundred tokens or more; a draft never does. On top of that the drafter takes 56–86 ms a step on the CPU, and its drafts were accepted less often than in step 14 (77 / 47 / 43 % against 85 / 67 / 52 % at a draft of 3).
- So the batched read is a win for prompts and follow-ups only, not for generation, with or without a drafter.

### Step 41, why a draft cannot ride the faster reading (2026-11-30, `union_curve.py` on step 18's routing log; offline, not registered)

The operator (2026-11-30): "I thought a reading speed 5x quicker would gain some riding the forward pass. What is your take?"

Distinct experts a layer touched by consecutive generated tokens taken N at a time (935 tokens, exact routing), against uniformly random routing:

| tokens in a pass N | distinct experts a layer | expert cost a token | against one at a time | random routing, cost a token |
|---|---|---|---|---|
| 1 | 8.0 | 8.00 | 1.00 | 8.00 |
| 2 | 14.1 | 7.03 | 0.88 | 7.92 |
| 4 | 24.7 | 6.18 | 0.77 | 7.75 |
| 8 | 42.5 | 5.31 | 0.66 | 7.44 |
| 16 | 69.8 | 4.36 | 0.55 | 6.87 |
| 64 | 149.9 | 2.34 | 0.29 | 4.44 |
| 128 | 196.0 | 1.53 | 0.19 | 2.80 |
| 512 | 274.2 | 0.54 | 0.07 | 0.75 |

- The faster reading is not a faster forward pass: it is many tokens sharing each expert load, and the sharing only becomes large at hundreds of tokens (a 512-token batch loads 0.54 experts a token a layer; one token, 8).
- Neighbouring tokens do share experts (4 consecutive tokens touch 24.7, not the 31 of random routing), but one-token decoding already collects that sharing through the slot cache: the previous tokens' experts are still in the slots (37 % of a token's experts at exact). So verifying 4 drafted tokens in one pass loads about as many experts as decoding them one after another (measured: 4.0–4.1 one-token passes). Batching adds only the sharing between tokens too far apart for 17 slots to remember, which a prompt has and a draft does not.
- What a pass shares regardless of its size is the fixed part, about 32 ms (step 32): 11 % of an exact token, 30 % of a leaned one. A drafted token that is rejected is paid in full, and the drafter's 55–86 ms a step on the CPU costs more than that fixed part. So there is no margin here.
- Where drafting would pay: where a token's time is mostly the fixed part, i.e. with the experts resident (step 32's frozen ceiling, 31 ms a token; or a machine that holds most experts in memory) and the drafter on a card. There a pass of 2–4 tokens costs little more than one, and DFlash's 1.8–3 tokens a step would be close to its usual speedup.

## Step 42: the whole set together, slots against batching, and a long prompt (2026-11-30/12-01, night)

The operator (2026-11-30): "Go ahead and work on the 3 items overnight. We have come this far, so I would like to see how far this can be pushed for 1T class models." The three items, as proposed: (1) one window with every lever that has paid, the trade between a 17th or 18th slot and batched reading, and a long-context run; (2) the remaining per-wave exchange between the cards in batched reading; (3) the routing moved onto the cards, as a prototype.

**On the way, peer copies are not a lever here.** I meant to try `GGML_CUDA_P2P=1` (peer copies over the NVLink bridge) for item 2. Reading `ggml-cuda`: with two cards and no NCCL the tensor split's sums go through the internal AllReduce pipeline (`ggml-cuda/allreduce.cu`), which always stages through pinned host memory over PCIe ("targets setups without NVLink"), converting f32 to bf16 on the way by default (`GGML_CUDA_AR_BF16_THRESHOLD=1`). `GGML_CUDA_P2P` only enables peer access for `cudaMemcpyPeerAsync`, which that pipeline does not use. So the arms with it were dropped before running. Two consequences for the notes: a wave's exchange is 4.1 MB a card in bf16, not 8.3 MB (about 14 GB a follow-up a card, not 27), and it travels down the same PCIe links as the uploads.

**Window A** (`measure_followup.py`, step 38's three-turn conversation, every arm with the step-36 switches; the batched arms with skipping waves, the per-wave sum and the three read changes): exact and at a lean of 1, each as 17 slots one token a pass (`e17`, `l17`), 16 slots in 512-token batches (`e16w`, `l16w`), 17 slots in 256-token batches (`e17w256`, `l17w256`: does a smaller batch leave room for the 17th slot?), and 18 slots with the guess slot at a context of 4,096 (`e18g4k`, `l18g4k`). Card 0 holds 644 MiB of desktop and remote sessions at the start.

**Registered 23:19, before it runs:**
- One token a pass, 17 slots: as step 38 (exact: follow-ups 3.2–3.3 tok/s, generation 3.4 then 3.1–3.2; lean 1: follow-ups 7.4–8.3, generation 8.0–8.3 then 6.4–7.2).
- 16 slots in 512-token batches: as step 41 (follow-ups 16–18 exact, 23–26 leaned), generation 1–2 % under 17 slots.
- 17 slots in 256-token batches, if it fits (even odds): a follow-up of 336 or 368 tokens becomes two batches (256 + 80, 256 + 112), about 1.4 times the loads, so 11.5–13 tok/s exact and 16–19 leaned, with 17 slots' generation.
- 18 slots + guess slot at 4,096, if it fits (even odds with the remote sessions on card 0): generation +1.5 % exact and +6 to +9 % leaned over 17 slots (step 37), reading as one token a pass.
- **The trade, as a chat turn that reads 350 new tokens and writes 500:** exact, about 260 s at 17 or 18 slots one token a pass against about 180 s at 16 slots batched; leaned, about 115 s against 87 s. Batched reading should win any turn that does not write more than about 3,000 tokens leaned (17,000 exact) for each 350 it reads, and a context of 4,096 cannot hold such turns anyway. So I expect to recommend 16 slots batched as the one configuration for chat, and 18 slots only for a short, generation-heavy context.

**Window B, a long prompt** (`measure_mimo.py --prompt-file results/longctx_texts/steps39_41_question.txt`: these notes' steps 39–41 and a question about them, 3,278 words, about 5,000 tokens; 16 slots, 512-token batches with all the batched read's switches, 256 tokens of answer, context 8,192; exact, then a lean of 1). **Registered 23:19, before it runs:** a 512-token batch touches about 290 of a layer's 384 experts, about 0.57 loads a token a layer against 0.85 for a 336-token follow-up, so the long prompt reads faster a token than a follow-up: **20–25 tok/s exact (about 3.5–4 minutes for the prompt, against about 25 minutes one token a pass), 25–30 leaned.** Generation at a context of ~5,000 about as at a short one (MiMo's attention costs little next to the experts' loads): 3.2–3.4 tok/s exact, 6.5–8 leaned.

### Step 42, result: window A (2026-11-30 23:19–23:41, `results/followup_window_20261130_231954.json`; the tables from `followup_table.py`)

| arm | slots / `-ub` / ctx | first prompt, cold (89) | follow-ups, hot (336 / 368) | generation, first turn (256) | after the follow-ups (32 each) | RAM share |
|---|---|---|---|---|---|---|
| **exact, 16 slots in 512-token batches** (`e16w`) | 16 / 512 / 8192 | 6.51 | **16.41 / 17.95** | 3.41 | 3.19 / 3.07 | 77 % |
| exact, 17 slots one token a pass (`e17`) | 17 / 1 / 8192 | 3.46 | 3.28 / 3.31 | 3.44 | 3.19 / 3.15 | 68 % |
| exact, 17 slots in 256-token batches (`e17w256`) | 17 / 256 / 8192 | 6.53 | 11.07 / 11.61 | 3.42 | 3.12 / 3.14 | 80 % |
| exact, 18 slots + guess slot (`e18g4k`) | 18 / 1 / 4096 | out of memory on card 0 | | | | |
| **lean 1, 16 slots in 512-token batches** (`l16w`) | 16 / 512 / 8192 | 9.28 | **23.02 / 25.85** | 8.00 | 6.65 / 6.91 | 92 % |
| lean 1, 17 slots one token a pass (`l17`) | 17 / 1 / 8192 | 7.36 | 7.75 / 8.29 | 8.66 | 7.10 / 6.78 | 86 % |
| lean 1, 17 slots in 256-token batches (`l17w256`) | 17 / 256 / 8192 | 9.18 | 17.10 / 18.57 | 8.13 | 6.49 / 6.81 | 92 % |
| lean 1, 18 slots + guess slot (`l18g4k`) | 18 / 1 / 4096 | out of memory on card 0 | | | | |

A chat turn that reads R new tokens and writes W, at each arm's follow-up read rate and first-turn generation rate:

| arm | read 350, write 500 | read 350, write 2,000 | read 2,000, write 500 |
|---|---|---|---|
| exact, 16 slots batched | **167 s** | **608 s** | **263 s** |
| exact, 17 slots one token a pass | 251 s | 687 s | 752 s |
| exact, 17 slots in 256-token batches | 177 s | 616 s | 323 s |
| lean 1, 16 slots batched | **77 s** | **264 s** | **144 s** |
| lean 1, 17 slots one token a pass | 101 s | 275 s | 307 s |
| lean 1, 17 slots in 256-token batches | 81 s | 266 s | 174 s |

- **The runs repeat:** 16 slots batched read the follow-ups at 16.41 / 17.95 exact (step 41: 16.40 / 17.95) and 23.0 / 25.9 leaned (23.6 / 25.7); one token a pass at 17 slots within 1 % of step 38.
- **16 slots in 512-token batches is the configuration for chat**, as registered: a 350-token question with a 500-token answer takes 167 s exact against 251 s at 17 slots one token a pass (registered about 180 against 260), 77 s leaned against 101 (registered 87 against 115). With these rates 17 slots one token a pass only wins a turn that writes more than about 3,100 tokens leaned (about 33,600 exact) for each 350 it reads.
- **What batching costs the generation:** exact −0.9 % on the first turn (3.41 against 3.44), nothing measurable after the follow-ups. Leaned the first turn was −7.6 % (8.00 against 8.66), but leaned runs differ by a few percent from run to run (the lean follows the slots, which follow the loads' timing), and 17 slots in 256-token batches generated at 8.13, so most of that gap is the batched read leaving the slots and the RAM cache holding the last wave's experts instead of the last tokens', not the missing slot.
- **17 slots fit with 256-token batches** (registered even odds): they read follow-ups at 11.1 / 11.6 exact (registered 11.5–13) and 17.1 / 18.6 leaned (registered 16–19), each follow-up split into two batches; they lose to 16 slots in 512-token batches on every turn in the table.
- **18 slots did not fit** (registered even odds): tonight the desktop and two remote-desktop processes hold about 640 MiB of card 0. An 18th slot needs them closed.

### Step 42, result: window B, a long prompt (2026-11-30 23:41–23:52, `results/mimo_measure_20261130_234126_longctx-exact-w/`, `…_234739_longctx-lean1-w/`)

| 16 slots, 512-token batches | exact | lean 1 |
|---|---|---|
| **the prompt, 6,144 tokens** | **253.4 s, 24.24 tok/s** | **206.2 s, 29.80 tok/s** |
| generation at a context of ~6,200 (255 tokens) | 2.95 tok/s (338.5 ms a token) | 6.49 tok/s (154.1 ms) |
| of which waiting for loads / the rest, a token | 298 / 40 ms | 114 / 40 ms |
| loads in the run, RAM share | 239,425, 85 % | 140,518, 96 % |
| waves (non-empty), the waves' stall | 39,168 (33,685), 121 s | 39,168 (25,060), 89 s |

- **A prompt of 6,144 tokens is read in 4.2 minutes exact and 3.4 leaned** (24.2 and 29.8 tok/s; registered 20–25 and 25–30), against about 31 minutes exact (3.3 tok/s) and 13 leaned (7.9) one token a pass. The prompt was longer than my estimate of 5,000 (numbers and tables tokenize densely). A full 512-token batch costs 41 ms a token exact against 61 ms in a 336-token follow-up: more tokens share each load. The answer is on topic (it reads from the notes that after the per-wave sum the batched read is bound by its loads again).
- **Generation at that context was slower than registered:** 2.95 tok/s exact (registered 3.2–3.4) and 6.49 leaned (6.5–8). Two parts: this answer needed more loads (waiting 298 ms a token exact against 264 ms averaged over `e17`'s tokens, 114 against 88 ms leaned), and the cards' own work a token grew from about 27 to about 40 ms, which is attention over ~6,200 tokens. Neither is a cost of the batched read itself.

## Step 43: a layer's batched output kept partial on each card, exchanged once (2026-12-01, night)

Item 2 of the night. Step 41's per-wave sum shrank each wave's exchange between the cards to [n_embd, n_tokens], but every wave still has one: about 3,300 a follow-up (48 waves a layer at 16 slots, a quarter of them empty), 4.1 MB a card each in bf16, staged through pinned host memory down the PCIe links the uploads use (step 42's note), and each a point where both cards wait for each other.

**`patch_wave_defer.py` (`LLAMA_MOE_STREAM_WAVE_DEFER=1`, with the per-wave sum):** sums are linear, so a layer's waves add their outputs into an accumulator that stays a partial sum on each card, and the cards exchange the layer's total once. The graph names every wave's accumulator but the last `moe_wacc_defer`; the two-card backend (`ggml-backend-meta.cpp`), when a subgraph's delayed exchange lands on a wave's sum and the next node adds it into such an accumulator (or starts one), takes the accumulator into the subgraph and does not exchange it; the last wave's accumulator is exchanged in its place, even where it ends the scheduler's split. The ordering token the next wave's host op takes (patch_skip_waves.py) now carries card 0's partial value, which that op never reads; the op still runs after both cards finish, because the scheduler synchronizes every card of the two-card backend before the copy. The same sum, its terms grouped differently and rounded to bf16 once a layer instead of once a wave.

**Registered 23:44, before it runs.** The gate: on MiMo (2 × 512 tokens, the per-wave exchange at 16 slots as the base) the deferred exchange sits within what reordering alone does (the per-wave exchange at 15 slots against 16, other waves and so the same sums in another order); same for OLMoE on both cards if its layers split across them (its q/k norms span the whole hidden vector and may not). The window (`measure_followup.py`, 16 slots in 512-token batches and 17 in 256, exact and leaned, each against its per-wave reference): about 3,240 fewer exchanges a follow-up, some 13.6 GB a card off the links and as many waits, so **the follow-ups read 8–15 % faster exact (16.4 / 18.0 → 18–20 tok/s) and 12–25 % faster leaned (23 / 26 → 27–31)**, more at 256-token batches where the waves are as many for fewer tokens; generation unchanged.

### Step 43, the gate (2026-12-01 00:03–00:21, `results/gate_20261201_wave_defer/`)

OLMoE cannot run on both cards (`LLAMA_SPLIT_MODE_TENSOR not implemented for architecture 'olmoe'`), so the gate is MiMo's alone: `llama-perplexity` over 2 × 512 tokens, each one micro-batch in waves, step 42's batched configuration. At 16 slots it ran out of memory on card 1 (it keeps every token's logits, 347 MiB more than the server; `failed_16slots/`), so the bases are at 15. My first reference was none: 14 and 15 slots both make waves of 7 (`n_slots/2` rounds down) and gave identical logits; 12 slots make waves of 6.

| against | per-wave exchange, 15 slots (PPL 2.2580) | deferred exchange, 15 slots (PPL 2.2828) |
|---|---|---|
| **deferred exchange, 15 slots** | **KLD 0.0082, max 0.154, same top 96.3 %, PPL ratio 1.011 ± 0.006** | |
| per-wave exchange, 12 slots (other waves) | KLD 0.0077, max 0.398, same top 96.3 %, PPL ratio 1.008 ± 0.007 | |
| deferred exchange, 12 slots (other waves) | | KLD 0.0061, max 0.135, same top 96.5 %, PPL ratio 1.000 ± 0.006 |
| per-wave exchange, 14 slots (the same waves) | identical (KLD 0) | |

- **The deferred exchange is exact up to the order of additions:** it moves the logits as much as running the per-wave exchange with other waves does (KLD 0.0082 against 0.0077), and the deferred runs agree with each other more closely (0.0061: their wave sums are added in f32 and rounded to bf16 once a layer, the per-wave ones each time). The per-wave base at 15 slots happens to be the low one: the other three runs' perplexities lie within 0.4 % of each other, 0.8–1.1 % above it, inside the 512 scored tokens' error.
- The perplexity runs already show the deferred exchange reading faster: 1,024 tokens in 18.7–18.8 s against 19.9–23.5 s per-wave (one run each, not the registered window).

### Step 43, result (2026-12-01 00:25–00:41, `results/followup_window_20261201_002529.json`)

| arm | slots / `-ub` | first prompt, cold (89) | follow-ups, hot (336 / 368) | generation, first turn | after the follow-ups | the waves' stall over the conversation |
|---|---|---|---|---|---|---|
| exact, per-wave exchange (`e16w`) | 16 / 512 | 6.50 | 16.40 / 17.96 | 3.40 | 3.16 / 3.07 | 21.7 s |
| **exact, deferred exchange** (`e16wd`) | 16 / 512 | 6.69 | **17.68 / 19.50** | 3.33 | 3.06 / 3.13 | 40.8 s |
| lean 1, per-wave exchange (`l16w`) | 16 / 512 | 9.15 | 23.61 / 25.82 | 8.21 | 6.51 / 6.96 | 13.8 s |
| **lean 1, deferred exchange** (`l16wd`) | 16 / 512 | 9.46 | **27.10 / 30.03** | 8.13 | 6.64 / 6.25 | 25.3 s |
| exact, deferred, 17 slots (`e17w256d`) | 17 / 256 | 6.64 | 11.74 / 12.48 | 3.43 | 3.24 / 3.10 | 55.7 s |
| lean 1, deferred, 17 slots (`l17w256d`) | 17 / 256 | 9.53 | 18.78 / 20.32 | 8.49 | 6.92 / 6.74 | 33.0 s |

- **The follow-ups read 8–9 % faster exact (17.7 / 19.5 against 16.4 / 18.0) and 15–16 % faster leaned (27.1 / 30.0 against 23.6 / 25.8)** (registered 8–15 % and 12–25 %: exact at the low edge). 17 slots in 256-token batches gained less, 6–10 % against step 42's (registered more).
- **Where the time went:** the waves' stall doubled in every deferred arm (21.7 → 40.8 s exact) while the reading time fell only 3.5 s, so the time outside the loads fell from about 33 s to 10 s of the conversation's ~51 s of reading: the per-wave exchange was most of a wave's own time, and most of what it freed went into waiting for loads. **The batched read is now load-bound**, at about 82 % of the links' floor for a follow-up (about 20,000 loads a follow-up, 9.1 MB a card each, at 11.7 GB/s ≈ 15.5 s against 19 s); one wave of preload ahead (8 experts in 16 slots) is as deep as the slots allow.
- Generation is unchanged within the runs' spread (exact first turns 3.33–3.40 here, 3.41 in step 42), as registered. On a chat turn the gain is small (350 read + 500 written: 169 against 167 s exact, the generation spread larger than the 1.6 s saved; 74 against 75 s leaned); on a long read it shows (2,000 + 500: 258 against 263 s exact, 132 against 142 leaned).

## Step 44: the routing on the cards (2026-12-01, night)

Item 3 of the night, as a prototype. One token a pass, every streamed layer runs the loader's remap as a CPU op between two parts of the graph: the cards finish the router and the lookahead, the scheduler waits for both cards, copies the routing to the host, runs the remap (which waits for any missing experts' loads), copies the slot ids back to both cards and launches the rest; about 140 such splits a token, the cards idle through each.

**`patch_gpu_route.py` (`LLAMA_MOE_STREAM_GPU_ROUTE=1`, with the one-copy hint path and `-sm tensor` or one card):** at a one-pass layer the routing is a flagged CONT that ggml-cuda runs as a one-block kernel: card 0 writes the routing and guesses into the next entry of a ring in pinned host memory, then its request number; every card waits (polling with nanosleeps) for the answer number and copies the entry's slot ids into its output. A loader thread (`route_loop`) waits for requests, runs the same remap function on the same inputs (missing experts load as before, on the loader's own threads and streams), writes the slot ids, then the answer. Each card counts its calls in a device variable; the cards run the same graph, so the counts agree. A token's graph then runs on the cards from end to end. Batched prompts' waves keep their host ops.

**Registered 23:44, before it runs.** The gate (OLMoE on one card, one token a pass): logits identical to the host op's (KL divergence 0, the same top token everywhere) and the same text. MiMo (`stripe_window.py`, the best configuration ± the switch, A B B A): **frozen experts (step 32's lean of 1,000, guessing paths on; 33.3 ms a token in step 36) 22–28 ms a token**; the routing round trips are most of what a frozen token spends outside the cards' computing. **Exact +2–6 % (3.45 → 3.5–3.65 tok/s), lean 1 +6–15 % (8.4–8.7 → 9–10)**, the same 7–17 ms a token saved, a larger share of a leaned token; exact text identical to the host op's.

### Step 44, the first gate hung (2026-12-01 00:03–00:10, `results/gate_20261201_gpu_route/hung_lazy/`)

Both runs with the switch hung on the first token and were stopped by their 10-minute timeouts; the host-op runs were fine. The main thread spun at 100 % in a CUDA wait, every other thread sat in a futex, and the routing thread had taken the first request (the loader's I/O threads, which the first remap starts, existed). **`spin_test.cu` reproduces it in 40 lines:** while one kernel spins waiting for the host, the main thread's first launch of another kernel returns at once, but under CUDA's default lazy module loading another thread's ordinary host-to-device copy then never returns; with `CUDA_MODULE_LOADING=EAGER` the same program passes (64 MiB copied in 11 ms). On the first token every kernel after the routing kernel is launched for the first time while it waits, so the loads it waits for can never be uploaded. (NVIDIA's notes on lazy loading warn of exactly this for kernels that wait on other work.) A second test (`spin_test2.cu`) found one more pair the driver serializes: while the main thread waits in a copy into pageable memory queued behind the spinning kernel, another thread's `cudaMalloc` or `cudaMallocHost` hangs; ordinary copies still pass, and the loader allocates nothing on its threads once started.

**The patch now requires `CUDA_MODULE_LOADING=EAGER`**, and without it warns and routes on the host. Eager loading loads all 145 of the library's device images at start, which may cost card memory where 17 slots leave little.

**Registered 00:22, before the rerun:** the predictions of 23:44 stand (the gate: identical logits and text; frozen 22–28 ms a token; exact +2–6 %, lean 1 +6–15 %), every step-44 arm, references included, with eager loading. A probe (16 tokens, 17 slots, lazy then eager) measures the memory: I expect 100–250 MiB a card more; if 17 slots then no longer fit beside the remote sessions, the windows will show it as out-of-memory arms.

### Step 44, the gate with eager loading (2026-12-01 00:22–00:23, `results/gate_20261201_gpu_route/`)

OLMoE on one card, one token a pass, both arms with `CUDA_MODULE_LOADING=EAGER`: the routing on the card served 15,360 requests (1,024 tokens × 15 streamed layers), and against the host op the logits sit at the KL-divergence tool's floor (mean 1 × 10⁻⁶, max 4.9 × 10⁻⁵, the top token the same everywhere; identical runs show a mean of 0 and a max near 6 × 10⁻⁵ in this tool); the 96 generated tokens are the same text (2,025 requests), at 39.4 tok/s both ways. So it works, and is exact for every practical purpose. My guess for the mean of 1 × 10⁻⁶ rather than 0, not checked: a token's graph is now one piece, so ggml-cuda can fuse kernels across what used to be split boundaries. (The gate ran on the 23:52 build: the eager check first failed to compile, an escaping slip in my patch script, fixed and rebuilt at 00:23; the routing code itself is the same. The chain's threshold demanded a KLD under 1 × 10⁻⁶, so step 44's windows run in a chain of their own after step 43's.)

**The memory probe** (`results/step44_eager_vram_{LAZY,EAGER}.csv`, MiMo at 17 slots, 16 tokens): eager loading costs **110 MiB a card** (peaks 23,644 / 23,014 MiB against 23,534 / 22,904 lazy; registered 100–250), and 17 slots still fit beside the remote sessions.

### Step 44, a second hang on two cards, and two more settings (2026-12-01 00:41–01:17, `results/stripe_window_20261201_004059.json`; the hangs in `results/mimo_measure_20261201_005643_route-hang-gdb/`, `…_route-hang-gdb2/`)

- **The window's first pairs ran:** frozen experts 32.38 ms a token without the routing on the cards and **31.28 ms with it** (CUDA graphs on in both), exact without it 290.21 ms (step 32's to the hundredth). **The registered 22–28 ms frozen was wrong by far:** after step 36's switches the 69 host round trips cost about 16 µs each, 1.1 ms a token; a frozen token is the cards' own work (the always-loaded weights and the resident experts read once a token, 140 exchanges, the gaps between kernels).
- **Exact with the routing hung** after the prompt's echo (stopped at 632 s; a window stops at a failed arm, and the follow-up window and the two chains after it were stopped by hand). gdb as the parent (ptrace forbids attaching): the loader's workers waited for a read lock inside `cuMemcpyHtoDAsync` while the main thread held the driver in `cudaGraphInstantiate`, ggml-cuda instantiating a CUDA graph after its warm-up calls, which waits for the cards to go idle; the frozen run escaped because its remaps needed no uploads. **With `GGML_CUDA_DISABLE_GRAPHS=1` it hung again,** differently: the main thread in the AllReduce pipeline's `cudaEventSynchronize`, the routing thread waiting for a load, and the one worker with a load in flight in `cuStreamSynchronize` on its decode stream, whose kernel never ran although the card had idle SMs. CUDA serves a process's streams with 8 hardware queues by default, so a decode stream can share the compute stream's queue and wait behind the routing kernel. **With `CUDA_DEVICE_MAX_CONNECTIONS=32` and graphs off the exact run completed** (10,336 routing requests); with 32 queues and graphs on it hung again. The patch now requires all three settings, and without them warns and routes on the host.

**Registered 01:22, before the rerun** (`stripe_window.py`, every arm with eager loading and 32 queues; the routing arms with graphs off; references with graphs, and once each without, to separate the two): the frozen pair has measured the round trips at about 1.1 ms a token, so I expect graphs off alone to cost 0–3 ms a token, the routing (graphs off) level with the graphs-on reference exact (±1 %) and within ±2 % leaned, frozen 31–34 ms. If so, the routing on the cards is a working prototype without a speed gain on this machine: the round trip it removes was already cheap. (Step 45's registration of 00:29 predates step 43's finding that the batched read is load-bound and stands as written; its arms now carry the three settings.)

### Step 44, result (2026-12-01 01:37–01:57, `results/stripe_window_20261201_013718.json`; the gate passed again with all three settings at 01:24, `results/gate_20261201_gpu_route/`)

| 17 slots, eager loading, 32 hardware queues | ms a token | tok/s | against the reference | text |
|---|---|---|---|---|
| frozen, reference (CUDA graphs on) | 33.32 | 30.01 | | |
| frozen, routing on the cards (graphs off) | 32.95 | 30.35 | +1.1 % | |
| exact, reference, two runs | 289.78 / 289.42 | 3.45 / 3.46 | | October's |
| exact, graphs off | 292.44 | 3.42 | −0.9 % | October's |
| **exact, routing on the cards** (graphs off), two runs | 298.07 / 298.03 | 3.35 / 3.36 | **−2.8 %** | October's |
| lean 1, reference, two runs | 122.43 / 123.53 | 8.17 / 8.10 | | |
| lean 1, graphs off | 125.08 | 7.99 | −1.7 % | |
| **lean 1, routing on the cards** (graphs off), two runs | 125.85 / 123.46 | 7.95 / 8.10 | **−1.4 %** | |

- **The routing on the cards works and is exact on MiMo** (the reference text, the same misses within a handful), **but it is slower: −2.8 % exact** (registered level within ±1 %: wrong), **−1.4 % leaned** (registered within ±2 %), **+1.1 % frozen** (registered 31–34 ms). The CUDA graphs it must do without cost 0.9 % exact and 1.7 % leaned on their own; beyond that the routing costs another 1.9 % exact and nothing measurable leaned.
- So the prototype answers item 3: on this machine the host round trip it removes was already cheap (about 16 µs a layer after step 36's switches), and it brings costs of its own. My guess for the extra 6 ms an exact token, not yet checked: the kernel reads the mailbox in pinned host memory every 256 ns for as long as a layer's loads take, each read a transaction on the link the uploads use (`patch_route_poll.py` makes the interval a setting to test it). It is off by default and stays so.
- The 32 hardware queues cost nothing measurable exact with graphs on (289.4–289.8 ms against step 44's first window's 290.21 without them).

**Registered 02:24, the polling diagnostic, before it runs** (`patch_route_poll.py`, `GGML_MOE_ROUTE_POLL_NS`; exact, routing on the cards, graphs off; 4,096 ns between the kernel's reads of the mailbox against the 256 ns default, A B A): if the reads' traffic on the links is the routing's extra cost, 4,096 ns brings an exact token from 298 ms most of the way to graphs-off's 292 ms; if not, level within 1 ms.

**The polling diagnostic, result** (2026-12-01 02:34–02:43, `results/stripe_window_20261201_023423.json`; exact, routing on the cards, graphs off): 4,096 ns between the kernel's reads 298.21 and 297.74 ms a token, 256 ns 298.59 ms. **Level: the polling is not the cost** (registered: level within 1 ms if not). What else an exact token pays for the routing (about 6 ms against graphs off alone) I have not found; the cards' streams now wait for the host inside the graph instead of between splits, which changes how far ahead the host enqueues work, but that is a guess.

## Step 45: the batched read's waves through the routing mailbox (2026-12-01, night)

An extension of item 3 to the batched read. A micro-batch read in waves runs, at every wave of every layer, a CPU op that makes the wave's experts resident (waiting for its loads), starts the next wave's preload into the slots the wave before used, and writes the wave's slot ids; the scheduler waits for both cards before it and copies the ids to both cards after it. Step 42's long prompt had 6,532 scheduler splits a 512-token micro-batch, and step 42's `e16w` spent about 3 ms a wave outside waiting for loads, which the step-43 window splits into the exchange's share and the rest.

**`patch_gpu_waves.py` (`LLAMA_MOE_STREAM_GPU_WAVES=1`, with the routing on the cards and its eager loading):** a wave's slot op becomes the routing mailbox's second kind of request: card 0 writes the micro-batch's routing (up to 4,096 ids) and the wave's userdata into the ring entry, the loader thread runs the CPU op's own `llama_moe_stream_wave_ids` on them and writes the slot ids back, every card copies them into its ids tensor. The CPU op ran after the scheduler had waited for both cards, so it never refilled slots a card was still reading; now each card's kernel first records its call count in the mailbox, and the loader thread serves a request only once every card of the split has arrived (finished everything before it in its stream, the previous wave's GEMMs included). With the deferred exchange (step 43) and this, a micro-batch's layers run on the cards without a host round trip a wave.

**Registered 00:29, before it runs.** The gate (`results/gate_20261201_gpu_waves/`): OLMoE on one card, 4 × 512 tokens in waves at 16 slots, and MiMo on both cards, 2 × 512 at 15 slots with the deferred exchange: logits at the tool's floor against the CPU op (the same slots, the same sums). The window (16 slots in 512-token batches, deferred exchange, routing on the cards, eager loading; with and without this switch; exact and leaned): **the follow-ups read 10–25 % faster** than with the deferred exchange alone, by how much of a wave's time outside its loads was the round trip; generation unchanged (one token a pass already routes on the cards).

### Step 45, the gate: a fourth trap, then a pass (2026-12-01 01:56–02:24, `results/gate_20261201_gpu_waves/`; the hang in `hung_lazy_alloc/`)

- **OLMoE on one card passed at once:** the waves through the mailbox give the CPU op's logits exactly (KLD 0, max 6 × 10⁻⁵, the top token the same everywhere; 512 waves served), the read in the same time (1.67 against 1.65 s).
- **MiMo on both cards hung** (stopped by hand after 13 minutes; the chain marked the gate failed and skipped the window). gdb as the parent: a loader worker in `cudaMalloc` inside the packed decode (`ggml_backend_cuda_moe_unpack` makes this thread's device-side staging, its "arena", on first use), waiting for the driver's write lock; the other workers queued behind it on the decode's mutex; and the main thread, which with the waves on the cards never waits for the cards inside a micro-batch, had filled CUDA's launch queue and sat in `cudaLaunchKernel`, holding the lock as a reader until the waiting kernel would finish. **`patch_route_prepare.py`:** with the routing on the cards, the loader starts its I/O workers when it is made, each pins its staging and makes its decode resources on every card (`ggml_backend_cuda_moe_unpack_prepare`: arena, decode stream, 64 events, the decode tables), and the loader waits for all of them; nothing that takes the driver's lock exclusively happens later.
- **Then MiMo passed:** logits at the tool's floor against the CPU op (mean KLD 1 × 10⁻⁶, max 4.9 × 10⁻⁵, the top token the same everywhere; 7,590 waves served over 2 × 512 tokens), **and the 1,024 tokens were read in the same time** (18.70 against 18.73 s): the host round trip a wave was not what the batched read waits on, as step 43's window had shown (it waits on its loads).

### Step 45, result (2026-12-01 02:24–02:34, `results/followup_window_20261201_022413.json`)

| arm (16 slots, 512-token batches, deferred exchange, routing on the cards, eager loading, 32 queues, graphs off) | follow-ups, hot (336 / 368) | generation, first turn | the waves' stall | served from the cards |
|---|---|---|---|---|
| exact, the waves' slot op on the host (`e16wdr`) | 17.54 / 19.30 | 3.26 | 41.4 s | 21,624 routings |
| **exact, the waves through the mailbox** (`e16wdg`) | **17.09 / 18.93** | 3.25 | 43.2 s | 21,624 routings, 11,016 waves |
| lean 1, the waves' slot op on the host (`l16wdr`) | 26.61 / 29.72 | 7.62 | 25.8 s | 21,624 routings |
| **lean 1, the waves through the mailbox** (`l16wdg`) | **26.30 / 29.92** | 8.06 | 26.6 s | 21,624 routings, 11,016 waves |

- **No gain: −2.6 / −1.9 % exact, −1.2 / +0.7 % leaned** (registered +10–25 %, before step 43 showed the batched read waits on its loads: wrong). The waves wait on their loads either way (their stall 41–43 s exact), and a wave's host round trip, like a layer's in generation (step 44), costs little next to them.
- **It is stable:** both switches on, whole conversations ran through (every routing and every wave from the cards), the generation within the runs' spread.
- **What items 3 and its extension leave:** the routing and the waves on the cards work, are exact, and survive a conversation, with four CUDA settings and preparations that each cured a deadlock (eager module loading, no CUDA graphs, 32 hardware queues, the decode's resources made up front); on this machine they buy nothing, because the host round trips they remove were never what the cards waited on. They stay off by default.

## Step 46: a long prompt in larger micro-batches (2026-12-01, night)

Item 1's long-context run, continued, on step 43's finding: with the exchange deferred, the batched read waits on its loads (the waves' stall doubled to 40.8 s of the conversation's 51.2 s of reading, while the rest fell from about 33 s to 10 s). Every 512-token micro-batch sweeps a layer's experts again, about 290 of 384, so step 42's 6,144-token prompt was 12 sweeps. Larger micro-batches touch more experts each, but far fewer in all: from the union curve about 320 for 1,024 tokens and 350 for 2,048. They need larger compute buffers, which only fewer slots make room for (and the server cannot change either between the prompt and the answer).

`measure_mimo.py` gets `--batch` (`-b`, at least `-ub`). Arms, all exact, the deferred exchange and step 42's batched configuration, the long prompt, 64 tokens of answer: `-ub 512` at 16 slots (step 42's, now deferred), `-ub 1024` at 15 slots, `-ub 2048` at 14 (13 if 14 does not fit).

**Registered 00:34, before it runs:** `-ub 512`, deferred: about 26 tok/s (step 42's 24.2 plus the deferred exchange's +8 %). `-ub 1024` at 15 slots: about 45 % fewer loads (6 × 320 against 12 × 290 a layer), **40–45 tok/s**. `-ub 2048` at 14 slots: about 70 % fewer (3 × 350), **60–70 tok/s**, if it fits; the GEMMs grow but stay small next to the loads. Generation 3–8 % slower at 14–15 slots than at 16, so a large micro-batch is a configuration for long prompts with short answers, not for chat.

**Registered 01:35, a fourth arm before it runs** (after the first three: 25.1, 45.8 and 74.8 tok/s at `-ub` 512, 1,024 and 2,048): `-ub 4096` at 12 slots (the compute buffer about twice 2,048's, so two slots fewer). The prompt is then two micro-batches (4,096 + 2,048) touching about 370 and 350 of a layer's 384 experts, about 30 % fewer loads than three of 2,048, but waves of 6 instead of 7: **90–105 tok/s**, if it fits; generation at 12 slots 5–10 % under 16.

### Step 46, result (2026-12-01 01:24–02:16, `results/mimo_measure_20261201_*_longctx-ub*-defer/`)

The 6,144-token prompt of step 42, read exact with the deferred exchange and step 42's batched configuration, 63 tokens of answer after it:

| `-ub` | slots | the prompt | tok/s | against 512 | the waves' stall | generation after |
|---|---|---|---|---|---|---|
| 512 | 16 | 245.0 s | 25.07 | 1.00 | 185.5 s (76 %) | 2.86 |
| 1,024 | 15 | 134.1 s | **45.82** | 1.83 | 65.8 s (49 %) | 2.80 |
| 2,048 | 14 | 82.1 s | **74.83** | 2.98 | 13.2 s (16 %) | 2.78 |
| 2,048 | 13 | 83.2 s | 73.88 | 2.95 | 13.8 s (17 %) | |
| **4,096** | **12** | **65.9 s** | **93.21** | **3.72** | 5.2 s (8 %) | 2.72 |
| 4,096 | 11 | 71.8 s | 85.59 | 3.41 | 3.8 s (5 %) | 2.68 |

- **Larger micro-batches read a long prompt far faster: 4,096 tokens at 12 slots read the 6,144-token prompt in 66 s at 93.2 tok/s** (registered 90–105), 3.7 times 512-token batches and about 28 times one token a pass (31 minutes); 2,048 at 14 slots 74.8 tok/s (registered 60–70), 1,024 at 15 slots 45.8 (registered 40–45), 512 at 16 with the deferred exchange 25.1 (registered about 26). 11 slots at 4,096 were slower (85.6): waves of 5. Each micro-batch sweeps a layer's experts once, so fewer, larger ones sweep less, and at 2,048 tokens the waves hardly wait for loads any more (16 % of the read against 76 %).
- **The slots matter little to the read** (13 against 14 slots at 2,048: 73.9 against 74.8 tok/s) and little to the answer after it (2.72–2.86 tok/s exact at 12–16 slots over 63 tokens, a few percent). The cost is the server's: the compute buffer is sized for the largest micro-batch at start, so a server set up for long prompts runs every answer with the fewer slots.
- So: for chat (short follow-ups, long answers), 16 slots in 512-token batches; for reading long documents (long prompts, short answers), 12 slots in 4,096-token batches (14 in 2,048 if memory is tighter). At 4,096 tokens the two-card backend's fallback exchange buffer (sized for one wave's whole down projection, 768 MiB) failed to allocate on card 0 without harm: our exchanges never use it; at 2,048 it takes 384 MiB a card that sits unused, room a smarter sizing would give back. ("2 oom lines" in the chain's summary lines are the prompt's own words, these notes quoted back in the log, not errors.)

## Step 47: what the long-document configuration costs a chat (2026-12-01, night)

Step 46 found 12 slots in 4,096-token batches the fastest for reading long prompts; a server keeps one configuration, so what does it cost a conversation? `measure_followup.py` (now passing `-b` as at least `-ub`), step 38's three-turn conversation, arms `e12w4096d` and `l12w4096d` (12 slots, `-ub 4096`, the batched read's switches with the deferred exchange), against step 43's `e16wd` / `l16wd` (16 slots, `-ub 512`).

**Registered 02:43, before it runs:** the follow-ups (336 and 368 tokens) are one micro-batch either way, but waves of 6 instead of 8 make about a third more waves: reading 5–10 % slower (exact 16–18 tok/s against 17.7 / 19.5). Generation at 12 slots against 16: about 6–10 % slower exact (3.05–3.15 against 3.33), 10–15 % leaned (the lean favours what is in the slots). So the long-document configuration costs a chat turn of 350 read + 500 written roughly 8–12 % (exact ~185 s against 169).

### Step 47, result (2026-12-01 02:43–02:49, `results/followup_window_20261201_024341.json`, against step 43's `results/followup_window_20261201_002529.json`)

| arm | slots / `-ub` | follow-ups, hot (336 / 368) | generation, first turn | after the follow-ups | read 350, write 500 | read 350, write 2,000 |
|---|---|---|---|---|---|---|
| exact, the chat configuration (`e16wd`) | 16 / 512 | 17.68 / 19.50 | 3.33 | 3.06 / 3.13 | **169 s** | **619 s** |
| exact, the document configuration (`e12w4096d`) | 12 / 4,096 | 17.28 / 19.30 | 3.14 | 3.01 / 2.90 | 179 s | 657 s |
| lean 1, the chat configuration (`l16wd`) | 16 / 512 | 27.10 / 30.03 | 8.13 | 6.64 / 6.25 | **74 s** | **258 s** |
| lean 1, the document configuration (`l12w4096d`) | 12 / 4,096 | 24.26 / 26.97 | 6.88 | 5.95 / 5.67 | 86 s | 304 s |

- **The document configuration costs a chat turn 6 % exact and 16 % leaned** (registered 8–12 % exact). Its follow-ups read 1–2 % slower exact (registered 5–10 %) and 10 % leaned; its generation is 5.7 % slower exact (registered 6–10 %) and 15 % leaned (registered 10–15 %): the lean favours what is in the slots, and 12 hold less.
- It wins any turn that reads a long prompt: a 2,000-token question is one micro-batch at 4,096 tokens but four at 512, about 27 s against 80 s by step 46's rates (the table's 2,000-token column uses the follow-ups' rate and so leaves that out).
- So the advice stands: **16 slots in 512-token batches for conversation, 12 slots in 4,096-token batches for long documents**; with prompts of a few thousand tokens and answers of a few hundred, the document configuration is the better one even for chat.

## Step 48: the fastest configurations at a lean of 0.5, context 8,192 (2026-12-01, morning)

The operator (2026-12-01): "So what is the state of the fastest pro streaming config this morning in terms of prompt read and generation speed with the larger available context and minimal perplexity gain?" (and: RustDesk now closes its remote connections every 10 minutes). Card 0 holds 661 MiB at the start (the remote-desktop daemon 260, VS Code 92, the display), about what it held through the night's windows, so 18 slots still do not fit. The context stays at 8,192; the lean at 0.5 (+0.3 % perplexity, level with NCCL's reordering, step 33). Arms: step 38's conversation at 16 slots in 512-token batches with the deferred exchange (`h16wd`), the same at 17 slots (`h17wd`, if it fits now), 17 slots one token a pass (`h17`); and step 46's 6,144-token prompt at 12 slots in 4,096-token batches.

**Registered 07:47, before it runs:** step 33 measured 5.99 tok/s at 0.5 (17 slots, one token a pass) before step 36's switches added 2–3 % to leaned runs: **`h17` 6.1–6.3 tok/s generation**, its follow-ups read at about that rate. **`h16wd`: follow-ups 21–24 tok/s** (between exact's 17.7 / 19.5 and lean 1's 27.1 / 30.0), **generation 5.8–6.1**. `h17wd`: even odds that it fits; if so the same reading and generation 2–4 % above `h16wd`. **The long prompt at 4,096: 98–106 tok/s** (exact 93.2; lean 1 read step 42's prompt 23 % faster than exact at 512, a lean of 0.5 about half that).

### Step 48, result (2026-12-01 07:47–07:57, `results/followup_window_20261201_074730.json`, `results/mimo_measure_20261201_075549_longctx-ub4096-s12-lean05/`)

| lean 0.5, context 8,192 | slots / `-ub` | first prompt, cold (89) | follow-ups, hot (336 / 368) | generation, first turn (256) | after the follow-ups | read 350, write 500 |
|---|---|---|---|---|---|---|
| batched, deferred exchange (`h16wd`) | 16 / 512 | 7.94 | 22.44 / 24.52 | 5.84 | 4.96 / 4.99 | 100 s |
| **batched, deferred exchange (`h17wd`)** | **17 / 512** | 7.92 | **22.80 / 24.15** | **6.04** | 5.12 / 4.77 | **98 s** |
| one token a pass (`h17`) | 17 / 1 | 5.51 | 5.58 / 5.88 | 5.93 | 5.24 / 4.97 | 145 s |
| the 6,144-token prompt, batched, deferred | 12 / 4,096 | | **95.91 tok/s (64.1 s)** | 4.01 after it (63 tokens) | | |

- **17 slots now fit with 512-token batches** (registered even odds; in step 39, with card 0 holding about 1 GB, they ran out of memory): the follow-ups read as at 16 slots and generation is 3.4 % faster (6.04 against 5.84, registered +2–4 %). **This is the configuration for conversation now:** a 350-token question with a 500-token answer in 98 s at a lean of 0.5.
- **Batched reading no longer costs the generation anything:** 17 slots batched generated at 6.04, 17 slots one token a pass at 5.93 (leaned runs differ by a few percent from run to run), while reading a follow-up four times as fast.
- Against registration: follow-ups 22.4–24.5 tok/s (registered 21–24), generation 5.84 at 16 slots (5.8–6.1); one token a pass 5.93 (registered 6.1–6.3, a little under); the long prompt 95.9 tok/s (registered 98–106, a little under: the lean narrows a 4,096-token batch's experts less than a 512-token one's; exact read it at 93.2).
- Side by side at a context of 8,192, a 350-read + 500-written turn: exact 169 s (16 slots, step 43), **lean 0.5 98 s**, lean 1 74 s (16 slots, step 43); the leans cost +0.3 % and +1.7 % perplexity (step 33's fit).

## Step 49: the 17th slot with a remote session open (2026-12-01, morning)

The operator (2026-12-01) found that RustDesk does not use GNOME's RDP server (checked: its Flatpak sandbox reaches only the portals; the portal's screencast and remote input are served by xdg-desktop-portal-gnome on gnome-shell's Mutter APIs; in PipeWire gnome-shell's screencast node feeds a stream named `rustdesk` directly; GNOME's daemon logged nothing when a RustDesk session began) and disabled GNOME Remote Desktop, which held 260 MiB of card 0 from boot. RustDesk's daemon holds 318 MiB of card 0 only while a session is open. Now, with a session open: card 0 holds 824 MiB (RustDesk 318, GNOME Settings 48, VS Code 95, the portal 16, the display), against 661 MiB this morning without a session (where 17 slots in 512-token batches fit) and about 1 GB in step 39 (where they did not). Arms (`measure_followup.py`, card memory sampled every 0.5 s): 17 slots in 512-token batches with the deferred exchange, exact (`e17wd`, not measured before) and at a lean of 0.5 (`h17wd`); and a probe of 18 slots one token a pass at the full context with the guess slot (`h18g`).

**Registered 08:38, before it runs:** from this morning's 17-slot one-token-a-pass peak (23,534 MiB on card 0 over a 650 MiB baseline) plus the 512-token batch's compute buffer (~330 MiB), 17 batched slots peak near 24,040 MiB over this baseline, against ~24,120 usable (24,576 less the driver's 453 MiB): **they fit, by under 100 MiB.** `h17wd` as this morning (follow-ups 22.8 / 24.2, generation 6.0); `e17wd` follow-ups as 16 slots exact (17.7 / 19.5) with generation 3.40–3.45 (16 slots: 3.33). **18 slots at the full context do not fit with a session open** (~24,860 MiB); without one they might (~24,190: 70 MiB over, not worth a run before the Settings window and the like are closed).

*Corrected 08:38, before any result is in:* my arithmetic for 18 slots was off. One slot more is ~660 MiB a card, so 18 slots one token a pass peak near 23,544 MiB over the baseline: **about 24,370 with this session open (some 250 MiB over the limit: they do not fit, as registered)**, and about 24,050 without a session (some 70 MiB under: they might fit then, by little; not the ~24,190 and "70 MiB over" written above).

### Step 49, result (2026-12-01 08:38–08:43, `results/followup_window_20261201_083832.json`, card memory in `results/step49_vram.csv`)

| arm, RustDesk session open (card 0 at 824 MiB before) | outcome | follow-ups, hot | generation, first turn |
|---|---|---|---|
| exact, 17 slots in 512-token batches (`e17wd`) | **crashed**: `CUDA error: out of memory` 64 s into its first answer | – | – |
| lean 0.5, 17 slots in 512-token batches (`h17wd`) | ran through, but one allocation failed on card 0 (61.69 MiB, after a follow-up's context checkpoint) | 22.14 / 24.54 | 5.95 |
| lean 0.5, 18 slots one token a pass, guess slot (`h18g`) | out of memory at load (registered) | – | – |

- **Card 0 peaked at 24,081 MiB**, about 40 MiB under the ~24,120 the driver leaves usable: 17 batched slots take about 23,260 MiB over the baseline, so they need card 0's other work at or under about 860 MiB to fit at all and about 700 MiB to fit with ~150 MiB to spare (registered: fit by under 100 MiB; the margin was even smaller and not reliable).
- **With a RustDesk session open (318 MiB), use 16 slots in 512-token batches** (3 % slower generation, the same reading); **without a session, 17**: with GNOME's RDP server gone, card 0's baseline without a session is about 500 MiB (the display, VS Code 95, the portal 16; GNOME Settings 48 while open), some 360 MiB of room. 17 batched slots during a session would need about 120 MiB more freed, e.g. VS Code's GPU process (95 MiB, it can run without hardware acceleration) and the Settings window (48).
- The lean-0.5 run's speeds match this morning's (22.8 / 24.2, 6.04) within the runs' spread. No exact numbers at 17 batched slots yet; that run is owed for a moment without a session.
