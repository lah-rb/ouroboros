# A 1T MoE from NVMe: MiMo-V2.6-Pro on two RTX 3090s

*2026-10-14. The detailed lab notes are in `README.md` in this folder; this page is the method and the result.*

## Result

MiMo-V2.6-Pro-RL runs on this machine at **about 0.8 tokens/s**, for both reading the prompt and generating. The model is 1.02 trillion parameters in total, with 42B active per token, and its file is 554 GB. The routed experts stream from a single NVMe drive into a small cache on the two 3090s.

| expert cache, slots per layer | prompt tok/s | generation tok/s | VRAM per GPU |
|---|---|---|---|
| 8 | 0.78 | 0.76 | 16.3 / 16.7 GB |
| 12 | 0.78 | 0.80 | 19.0 / 19.3 GB |
| 16 | 0.85 | 0.84 | 21.7 / 21.9 GB |

- It loads in 10–15 s, because only the 22 GB of always-used weights load up front.
- The reasoning it produced was correct mineralogy. With greedy decoding and a 256-token budget it was still reasoning when the budget ran out.

Whether this is useful depends on one thing: whether a 1T model's extra intelligence beats a smaller model that reaches a good answer faster. That calls for a quality-per-wall-clock comparison (see the end).

## Hardware

| part | details |
|---|---|
| GPUs | 2 × RTX 3090, 24 GB each, NVLink. PCIe 4.0 x8 each. |
| CPU | i9-13900KF, capped at 253 W / 5.5 GHz by `cpu-limits.service` |
| RAM | 128 GB; about 100 GB is usable as page cache |
| model drive | WD SN850X 4 TB, PCIe 4.0 x4 on CPU lanes, 6.9 GB/s reads (measured) |
| second drive | WD SN850X 2 TB boot drive, PCIe 4.0 x4 via the chipset, 6.9 GB/s |

Both drives read together at 13.8 GB/s, so the chipset link does not limit the pair (step 1 in `README.md`, `diskbench.py`).

## Method

### 1. The streaming mechanism: llama.cpp PR #25294

The PR is "llama : stream MoE routed experts from disk" by freedomljc. As of 2026-10 it is open and unmerged, so it is in neither llama.cpp nor llama-cpp-python.

How it works:
- The routed-expert weights stay in the GGUF file.
- Each MoE layer keeps a cache of expert "slots" on the GPU.
- After the router picks its experts for a token, a CPU op maps each expert to a slot. A pool of I/O threads loads the misses.
- Reads are buffered by default, so the Linux page cache acts as a free RAM tier. `--moe-stream-direct` bypasses it, and was slower in our tests.

Flags: `--moe-stream`, `--moe-stream-cache <NG|Ns>`, `--moe-stream-io-threads N`, `--moe-stream-direct`.

Constraints found here:
- The expert cache **always lives on the GPU**. `--cpu-moe` is ignored, so there is no RAM-resident cache in this PR.
- A micro-batch touching more distinct experts than the cache holds runs in waves, and waves need **at least 3 × experts-per-token slots per layer**. Processing one token per pass (`-ub 1`) needs only experts-per-token slots, but the prompt is then also processed one token at a time.
- **Output is not always bit-exact.** With every expert cached it is exact. When a batch runs in waves, the wave outputs are summed in a different order, and a greedy generation eventually flips a token. The unmerged PR does this too (validated on OLMoE; see `README.md`).
- **One context per model.**

### 2. Bringing the PR up to current llama.cpp

The PR is based on July 2026 code, and `mimo2` support has improved since. Two upstream fixes matter to MiMo-V2.6-Pro, which has a fused QKV with uneven K/V head sizes: the SWA pattern load (#28865) and tensor split for fused QKV with uneven K/V heads (#29294).

Branch `moe-stream-on-master` in `~/build/moe_stream/llama.cpp` merges origin/master into the PR:
- 26 conflict hunks in 10 files were resolved by `resolve_merge.py`, keeping both sides of every hunk.
- Upstream had also added its own MoE GPU cache (`--moe-cache-mib`) in the same functions.
- `use_mmap` became `load_mode` upstream.
- The PR's use of the expert count moved to `n_expert_used_max()`, because upstream made it per layer.

The build is CUDA, sm_86, and is kept separate from the llama-cpp-python vendored tree. A CPU comparison against the unmerged PR shows the merged build behaves the same.

### 3. The model

`ggml-org/MiMo-V2.6-Pro-RL-GGUF`, MXFP4 build, 7 parts, 554 GB, on the 4 TB drive.
- 70 layers: 1 dense, 69 MoE.
- 384 experts, 8 used per token.
- Hidden size 6144, expert FFN width 2048.

| tensors | type | size |
|---|---|---|
| routed experts | MXFP4 (native) | 531.35 GB; 20.04 MB per expert per layer |
| everything else | Q8_0 (router and norms F32) | 22.85 GB |

The published file is already the "native experts, Q8_0 elsewhere" layout, so no requantization was needed. A `llama-quantize MXFP4_MOE` dry run reports an identical size.

VRAM, against 48 GB:

| part | size |
|---|---|
| always-used weights | ~22 GB |
| expert cache | slots × 69 layers × 20 MB |
| KV and compute buffers | ~1–2 GB |

| slots per layer | cache |
|---|---|
| 24, the minimum for batched prompts | 33 GB, which does not fit |
| 16 | 22 GB, the largest that fits |
| 8, the minimum for `-ub 1` | 11 GB |

### 4. The run

```
llama-server -m MiMo-V2.6-Pro-RL-MXFP4-00001-of-00007.gguf -ngl 99 -sm layer -ts 1,1 \
    -c 8192 -fa on -ub 1 -b 512 --moe-stream-cache 16s --moe-stream-io-threads 8 --jinja
```

- One chat prompt of 89 tokens, a Raman identification question.
- Greedy decoding, 256 new tokens.
- Driven by `run_mimo.py`, one server per slot setting.
- The scraper mission was paused and LLMVP stopped for the window; both were restored afterwards.

## What limits the speed

Measured with `measure_mimo.py` (run `mimo_measure_20261014_170009`):
- 16 slots, 4 I/O threads, `-ub 1`, one chat turn: 89 prompt tokens plus 1,023 generated.
- `llama-completion` at `-lv 4`, which prints the PR's stream statistics at exit.
- Sampled once a second: `/proc/diskstats`, `/proc/<pid>/io`, `/proc/meminfo` and `nvidia-smi dmon`.

| measure | value |
|---|---|
| speed | prompt 0.79 tok/s, generation 0.76 tok/s; 1,473 s wall |
| expert lookups | 613,120: 36.4 % slot hits, 389,871 misses (22,604 of them cold) |
| **load stall** | **1,415 s of the 1,473 s wall (96 %)**; 18.5 ms per layer per token |
| expert bytes uploaded | 7.84 TB = 389,871 misses × 20 MB, about 7 GB per token |
| ...read from the drive | 4.83 TB (62 %) |
| ...served by the page cache | 3.0 TB (38 %); the page cache held 106–124 GB, about a fifth of the experts |
| model drive (SN850X, 6.9 GB/s ceiling) | median 3.36 GB/s, p90 3.65, max 5.19, never saturated |
| host-to-GPU (PCIe 4.0 x8 per card) | mean 6.2 GB/s for both cards together; bursts to 12.5 GB/s per card. Layer split means the cards take turns. |

Reading it:
- **The GPUs spend 96 % of the run waiting on expert loads.** Per layer per token that is ~5.1 misses × 20 MB ≈ 102 MB: about 63 MB from the drive and 39 MB from RAM, then uploaded to the card.
- **The drive is not the bottleneck on its own.** It averages half its ceiling, because each layer's loads wait on the router before them and the upload after them, and the drive idles in between. The moving parts per layer:
  - the drive read: ~9 ms at 6.9 GB/s;
  - the RAM copies: a few ms;
  - the upload: ~8.5 ms at the 12 GB/s burst rate.
  
  These run at least partly one after another, which adds up to the observed 18.5 ms.
- **Projections** (estimates, not measured):
  - RAID0 halves the drive term, roughly 18.5 → 14 ms, so ~1.0 tok/s, about +30 %.
  - More I/O threads, measured (step 5 in `README.md`): 8 threads gives +6 % (0.82 tok/s); 16 adds nothing. The routing was identical across the runs, with the same 120,473 misses, so only the thread count changed.
  - Per 20 MB miss, ~3.3 ms is spent, which is the drive share (~1.8 ms) plus the upload (~1.6 ms) back to back. The threads queue on the layer's single device copy.
  - That makes tensor split, two copy queues at once, the next lever. Projected ~1.0 tok/s.
  - The hard ceiling on this rig: even with an infinitely fast drive, ~7 GB per token has to cross a PCIe 4.0 x8 link at ~12 GB/s, one card at a time. That is ~0.6 s per token, **about 1.5–1.7 tok/s**, unless the hit rate rises.
- **The hit rate is capped by VRAM.** 16 slots is 4 % of a layer's experts. The page cache, holding a fifth of the experts, served 38 % of the misses, so expert popularity is skewed.

Answer length (decisive for usefulness): at temperature 0 the 1,023 tokens were **all reasoning**. The model had not reached its final answer after ~22 minutes. The reasoning was strong:
- calcite: ν1 1086 (A1g), ν4 712 (Eg), 282/155 lattice modes (Eg), ν2 IR-only near 875, ν3 near 1430;
- aragonite: ν4 split into a 705/701 doublet by factor-group splitting (Z = 4, Pmcn);
- aragonite lattice modes near 206/155 against calcite's 282/155;
- densities 2.93 against 2.71 g/cm³, uniaxial against biaxial optics, and aragonite inverting to calcite near 400 °C.

A complete answer from this reasoning model is more than 1,000 tokens, so **more than 20 minutes per question** at today's speed.

## Next: is it useful?

The question is not tokens/s but **quality per wall-clock**.

Proposed head-to-head: MiMo-V2.6-Pro here against Qwen 3.8 Flash on the Mac.
- The same prompts, from the corpus's own hard cases: identification from bands, polymorph discrimination, derived values from tables.
- Blind-judged, as in `blind-tier-judging-procedure`.
- Wall-clock recorded per answer.

What would make the 1T model worth it: answers the smaller model gets wrong or cannot reach, not a small average gain.

Levers not yet pulled:
- RAID0 over both drives, for a 13.8 GB/s ceiling. This matters only if the drive is shown to be the limit, and the boot drive has ~128 GB free.
- A REAP-pruned Pro, with fewer experts, giving a smaller file and fewer misses.
- Speculative decoding with the shipped DFlash and MTP drafters. This is blocked by `-ub 1`: verifying several tokens needs batches, and batches need 24 slots, which do not fit.

## Reproduce

1. Build:
   ```
   ~/build/moe_stream/llama.cpp   (git checkout moe-stream-on-master)
   cmake -B build -G Ninja -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DCMAKE_BUILD_TYPE=Release
   cmake --build build --target llama-server llama-completion
   ```
2. Download, about 3 h at 50 MB/s:
   ```
   hf download ggml-org/MiMo-V2.6-Pro-RL-GGUF --include "MiMo-V2.6-Pro-RL-MXFP4-*" \
       --local-dir ~/models/moe_stream/mimo-v2.6-pro-rl
   ```
3. Run. First pause the mission and stop LLMVP so the GPUs are free. Then:
   ```
   python dev/moe_stream/run_mimo.py --slots 8,12,16
   python dev/moe_stream/measure_mimo.py --slots 16
   ```

Files in `dev/moe_stream/`:
- `README.md`: lab notes, steps 1–3.
- `diskbench.py`, `validate_olmoe.py`, `run_mimo.py`, `measure_mimo.py`, `resolve_merge.py`.
- `results/`.
