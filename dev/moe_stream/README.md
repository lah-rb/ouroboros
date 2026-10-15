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
