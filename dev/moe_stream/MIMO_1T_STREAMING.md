# A 1T MoE from NVMe: MiMo-V2.6-Pro on two RTX 3090s

*2026-10-14, updated 2026-12-01. The detailed lab notes are in `README.md` in this folder; this page is the method and the result.*

## Result

MiMo-V2.6-Pro-RL runs on this machine at **about 0.8 tokens/s**, for both reading the prompt and generating. The model is 1.02 trillion parameters in total, with 42B active per token, and its file is 554 GB. The routed experts stream from a single NVMe drive into a small cache on the two 3090s.

| expert cache, slots per layer | prompt tok/s | generation tok/s | VRAM per GPU |
|---|---|---|---|
| 8 | 0.78 | 0.76 | 16.3 / 16.7 GB |
| 12 | 0.78 | 0.80 | 19.0 / 19.3 GB |
| 16 | 0.85 | 0.84 | 21.7 / 21.9 GB |

- It loads in 10–15 s, because only the 22 GB of always-used weights load up front.
- Tensor split across the two cards also runs, exactly, with a two-hunk patch. On its own it is no faster (0.82 tok/s either way), because the limit is the host's read path, not PCIe.
- **Best so far: 1.28 tok/s, prompt and generation alike.** The ingredients:
  - tensor split;
  - three patches to the PR's loader: chunked parallel reads, pinned staging and upload overlap;
  - the model re-split so that every layer's `ffn_down_exps` sits on the boot drive, which lets each load read from both drives at once.
  
  The output is identical to the PR's at every step. See steps 8–10 in `README.md`.
  - On one drive the best is 1.10 tok/s, at ~80 % of that drive's read floor.
- The reasoning it produced was correct mineralogy. With greedy decoding and a 256-token budget it was still reasoning when the budget ran out.

- **2026-11-28: 2.5 tok/s** (2.57 sustained over a 1,024-token answer): a three-drive RAID0 stripe read with O_DIRECT, a 96 GiB RAM cache of expert slabs in the loader, and uploads to both cards at once. See the three updates below; October's numbers in this section were all measured with a shared page cache.

- **2026-11-29: 2.92 tok/s** (2.93 sustained over a 1,024-token answer, 5.8 minutes of generation), with the output unchanged: reading ahead of the routing (+5 %), and then one kernel parameter, `iommu.passthrough=1` (+14 %). See the two updates of that date below.

- **2026-11-29, evening: 3.08 tok/s exact,** by loading the next layer's likeliest expert while the cards compute the current one (step 23). **And 4.1 to 5.1 tok/s if the output may differ:** a router that leans towards the experts already loaded (step 24) picks the same top token as the exact model on about 95 % of positions and leaves the perplexity where it was; what it does to hard reasoning is not measured.

- **2026-11-29, 18:00: 3.18 tok/s exact** with the expert weights packed losslessly (0.91 of their bytes) and decoded on the cards (step 25); 4.2 and 5.3 tok/s with the routing lean at 0.2 and 0.5.

- **2026-11-29, night: 3.34 tok/s exact** with a packing format the cards decode faster (step 26). With the routing lean: 5.5 tok/s at 0.5, which costs nothing measurable in perplexity on text the model has not seen (no more than reordering the cards' sums does), 7.0 tok/s at 1 for about 2 % perplexity, 9.7 tok/s at 2 for about 8 % (step 27).

- **2026-11-30: 3.45 tok/s exact** with a third packing format (0.906 of the bytes; step 31). The routing lean's cost and speed, every tenth from 0.5 to 2 (step 33):

  | routing lean | perplexity change (fitted) | same top token as exact | tok/s | × exact |
  |---|---|---|---|---|
  | 0 (exact) | 0 | 100 % | 3.45 | 1.00 |
  | 0.5 | +0.3 % (level with NCCL's reordering) | 92.9 % | 5.99 | 1.73 |
  | 0.6 | +0.5 % | 92.2 % | 6.42 | 1.86 |
  | 0.8 | +1.0 % | 91.7 % | 7.47 | 2.16 |
  | 1.0 | +1.7 % | 91.4 % | 8.02 | 2.32 |
  | 1.5 | +4.5 % | 89.0 % | 10.56 | 3.06 |
  | 2.0 | +9.0 % | 85.8 % | 12.78 | 3.70 |

  There is no knee: the perplexity cost grows about as the lean to the power 2.4, measurably from 0.6–0.7 on, and what a percent of perplexity buys in speed falls fourfold from 0.5 to 2. NCCL's reordered sums, a harmless change, keep the top token on 94.7 % of positions. Task accuracy in free generation is not measured.
- **The ceiling of this setup is about 32 tok/s** (step 32): with every expert the first token used frozen on the cards and nothing loaded again, a token takes 31.3 ms. The exact configuration runs at 11 % of that.
- **No dip in the lean's cost** (step 35): the 1.7 that read low in step 33 reads between its neighbours on three new, longer texts and in repeats (+0.03 ± 0.35 points against its neighbours over six texts); single leaned runs move by 1–3 points, and how much a lean costs depends on the text (about 1 % at 1.5–1.9 on MiMo's own reasoning, 4–5 % on code, 6–12 % on the notes' prose).
- **The guessing paths' overhead, mostly won back** (step 36): with nothing to load, the read-ahead and upload-ahead cost about 4 ms a token; fetching the routing and the guesses in one copy, a one-warp top-k for the guesses, and a cache that stops the two-card backend rebuilding every split's subgraphs on every call bring that to 1.7 ms. Exact speed does not move (the links are the wall); leaned runs gain 2–3 %. All exact, each behind a switch: `onecopy=1@topk=1@gcache=1`.
- **A slot for the guess, and the 18th slot under a lean** (step 37): an 18th slot (context 4,096) is worth +1.45 % exact, +2.7 % at a lean of 0.8 and +6.6 % at 1, because the lean favours whatever is in the slots; reserving it for the upload-ahead's guess (`gslot=1`) adds +1.2 % / +0.65 % under those leans, is level exact, and made leaned runs come out the same twice. Fastest leaned so far: 8.63 tok/s at a lean of 1 with `ctx=4096@slots=18@gslot=1`. DFlash stays negative under a lean (−25 % at a lean of 1): two tokens' experts barely overlap, so a two-token pass still costs 1.92 times one.
- **Reading follow-ups at 18 tok/s exact, 26 leaned** (steps 40–41): the batched read was not bound by the drives but by the two cards all-reducing every wave's whole down projection; with each wave weighting and summing its pairs first (`patch_wave_sumk.py`) and reading ahead of the waves (`patch_wave_reads.py`), a ~350-token follow-up is read at 16.4–18.0 tok/s exact (5.5× one token a pass) and 23.6–25.7 at a lean of 1. The DMI link is not saturated by the two chipset drives but is ~97 % used: a fourth drive in the board's PCH x4 slot would add ~0.5 GB/s. DFlash stays negative (−16 to −64 %): a draft's verification costs as many one-token passes as it has tokens, batched or not.
- **Reading the prompt in batches** (step 39): `patch_skip_waves.py` (`LLAMA_MOE_STREAM_SKIP_WAVES=1`, `-ub 512`, 16 slots) runs a large micro-batch in waves of eight experts, each loaded once a batch, skipping rather than computing the pairs of other waves. A ~350-token follow-up is read at 10.4 tok/s exact against 3.1 one token a pass, and 12.1 against 7.9 at a lean of 1, with generation unchanged; the result matches a run without streaming bit for bit where the GEMM's shape allows and within reordered sums otherwise (OLMoE). Batched reading is bound by the drives, so read-side levers now speed reading alone.
- **The cards' spare memory** at 17 slots and an 8,192-token context: about 0.6 GB on card 0 (which also carries the desktop) and 1.2 GB on card 1, counting the 453 MiB a card the driver reserves. A slot takes 0.66 GB a card, so an 18th fits only with the context halved to 4,096 tokens, and is worth +1.4 % exact (3.50 tok/s) and nothing measurable under a lean (step 34).

- **2026-12-01, the overnight items** (steps 42–46):
  - **Configurations, as chat turns** (step 42): 16 slots in 512-token batches is the one for chat. A question of 350 new tokens with a 500-token answer takes 167 s exact against 251 s at 17 slots one token a pass, and 77 s against 101 s at a lean of 1; 17 slots only win a turn that writes more than about 3,100 tokens leaned (33,600 exact) for each 350 it reads. 17 slots with 256-token batches fit and lose every turn; 18 slots do not fit while the remote-desktop sessions hold ~640 MiB of card 0. Peer copies over NVLink are not a lever: the two-card sums go through ggml-cuda's own AllReduce, staged through pinned host memory in bf16.
  - **One exchange between the cards a layer** (step 43, `patch_wave_defer.py`, exact): a layer's waves add into an accumulator kept partial on each card, exchanged once. Follow-ups read at 17.7 / 19.5 tok/s exact (+8–9 %) and 27.1 / 30.0 leaned (+15–16 %); the batched read is now bound by its loads, at about 82 % of the links' floor.
  - **Long prompts in larger micro-batches** (step 46), against 31 minutes one token a pass: a 6,144-token prompt reads at 25.1 tok/s in 512-token batches (16 slots), 45.8 in 1,024 (15 slots), 74.8 in 2,048 (14 slots), **93.2 in 4,096 (12 slots), 66 s.** Generation after it 2.72–2.86 tok/s. For documents, 12 slots in 4,096-token batches; for chat, 16 in 512 (the server sizes its buffers once).
  - **The routing on the cards** (step 44, `patch_gpu_route.py`): a token's graph stays on the cards, the routing exchanged through a pinned mailbox with a loader thread. It works and is exact, but needs `CUDA_MODULE_LOADING=EAGER`, `GGML_CUDA_DISABLE_GRAPHS=1` and `CUDA_DEVICE_MAX_CONNECTIONS=32` (each found as a deadlock: a kernel that waits on host work stalls whenever the host work needs the driver), and it buys nothing here: −2.8 % exact, −1.4 % leaned, +1.1 % with experts frozen (33.0 against 33.3 ms). The host round trip it removes costs only ~16 µs a layer since step 36's switches; a frozen token is the cards' own work. Its extra exact cost is not the kernel's polling of the mailbox (step 44's diagnostic).
  - **The waves through the mailbox** (step 45, `patch_gpu_waves.py`): the waves' slot op exchanged the same way (with an arrival barrier across the cards, and the decode's resources made before the first graph, the fourth deadlock cured) also works and is exact, and reads the follow-ups level (−2.6 to +0.7 %): the batched read waits on its loads, not on round trips. Both stay off by default.

- **2026-12-01, morning: the fastest configurations at a lean of 0.5** (+0.3 % perplexity, level with harmless reordering) **and the full context of 8,192** (step 48): **17 slots in 512-token batches** (they fit now that card 0 holds ~660 MiB of other work) with the deferred exchange read a ~350-token follow-up at **22.8–24.2 tok/s** and generate at **6.04 tok/s**: a 350-token question with a 500-token answer in 98 s (exact 169 s, lean 1 74 s). Batched reading no longer costs the generation anything (one token a pass: 5.93). For long documents, 12 slots in 4,096-token batches read a 6,144-token prompt at **95.9 tok/s** (64 s) and generate at 4.0 tok/s after it.

Whether this is useful depends on one thing: whether a 1T model's extra intelligence beats a smaller model that reaches a good answer faster. That calls for a quality-per-wall-clock comparison (see the end).

## Update 2026-11-28: the stripe, the read-ahead and the page cache

A second 4 TB SN850X went in on 2026-11-13, and `/mnt/stream` is an md RAID0 (512 KiB chunks) of one partition on it and one on the boot drive. The model's seven parts were copied there and compared byte for byte. Step 11 in `README.md` has the three windows; every run below produced October's text and the same 119,977 misses.

| generation tok/s | one drive | two drives, split by tensor | the stripe |
|---|---|---|---|
| October's settings, the page cache as other work left it | 0.93 | 1.18 | 1.05 |
| the stripe read without read-ahead in 512 KiB chunks, the same cache | 0.92 | 1.17 | 1.23 |
| the page cache freed first | **1.19** | **1.41** | **1.45** |

- **Striping alone was slower than the two-drive split.** The md device reads ahead 2 MiB (a plain drive 128 KiB), so at 2 MiB chunks the kernel read 27 % more bytes than the loader asked for. `LLAMA_MOE_STREAM_FADV_RANDOM=1` (`patch_fadvise_random.py`) turns read-ahead off on the model's files; with 512 KiB chunks the stripe then passes the split.
- **Freeing the page cache is the larger gain, on every layout:** +28 % on one drive, +19 % on the split, +18 % on the stripe.
  - The RAM tier is whatever the page cache has left for the model. On 2026-11-28 that was 43 GB of 120 GB: old training checkpoints sat on the kernel's active list, which it does not shrink while the model churns the rest.
  - `measure_mimo.py --free-cache` drops those files from the cache with `posix_fadvise` (no root). The model then holds 115 GB and RAM serves 46 % of the expert bytes, against 20 % before and 30–38 % in October.
- **O_DIRECT now has the chunked reads and pinned uploads too** (`patch_direct_chunked.py`, `LLAMA_MOE_STREAM_DIRECT_CHUNKED=1`): 1.42 tok/s on the stripe, against 1.33 for the PR's own O_DIRECT path. With the cache freed the buffered path is still ahead (1.45), because RAM serves nearly half the bytes.
- **RAID0 did not reach the ~1.6 tok/s projected below.** Through the page cache the stripe reads at about 10 GB/s, not the drives' 13.8, and the read wait is now 5 ms of a 9.6 ms stall. The uploads (2–3 ms) are the next limit.
- **Three drives:** a CPU read bench put a file-level three-drive layout 24 % over the two-member stripe for a cold layer. The operator took the simpler route the same evening, a third stripe member (next section).

At 1.45 tok/s a 1,000-token answer takes about 11.5 minutes.

## Update 2026-11-28, evening: three drives in the stripe

The first 4 TB drive sits on CPU lanes; the other two drives share the chipset's uplink. To give the stripe a member there, its 2.96 TB of data was copied to the second 4 TB drive and verified file by file, the mounts were swapped, and the first drive was repartitioned as a stripe member plus an empty volume. `/mnt/stream` is now a RAID0 of three equal members, 1.43 TiB. Step 12 in `README.md` has the window.

| generation tok/s, page cache freed | one drive | split | stripe, buffered | stripe, O_DIRECT chunked |
|---|---|---|---|---|
| two members (morning) | 1.19 | 1.41 | 1.45 | 1.42 |
| three members (evening) | 1.22 | 1.39 | 1.54 | 1.73 at 2 MiB chunks, **1.85** at 128 KiB |

- **O_DIRECT is now the fastest mode.** The three members give O_DIRECT 18.6 GB/s (12.8 on two) and the page cache path 12.7 GB/s (10.4). With two members, RAM's 46 % share of the bytes outweighed O_DIRECT's faster reads; with three it does not.
- **The best run is 1.85 tok/s:** 128 KiB chunks (the drives' largest single request), upload overlap, pinned staging, `LLAMA_MOE_STREAM_DIRECT_CHUNKED=1` with `--moe-stream-direct`. That is +45 % over October's 1.28 and passes the ~1.6 projected for RAID0 below. Chunks from 2 MiB down to 128 KiB each gain a little (1.73 → 1.85); 64 KiB loses it (1.71).
- A token costs 540 ms: 69 layers × 7.4 ms of stall (3.5 ms waiting on reads, 1.9 ms uploading) plus ~32 ms of compute. **A 1,000-token answer takes about 9 minutes.**
- The uploads and the gaps around each layer's reads are now as large as the reads. More drives would return less than the third one did.

## Update 2026-11-28, night: a RAM cache in the loader, and both cards at once

Four more levers were tried one at a time on the three-member stripe (step 13 in `README.md`); every run kept October's text.

| | generation tok/s |
|---|---|
| three-member stripe, O_DIRECT chunked at 128 KiB (the evening's best) | 1.85 |
| + each expert uploaded to both cards at once (`GGML_META_PARALLEL_SET=1`) | 1.89 |
| + a 96 GiB RAM cache of expert slabs (`LLAMA_MOE_STREAM_RAM_CACHE_GB=96`) | 2.51 |
| + a 17th cache slot per layer | **2.54** |
| the same over a 1,024-token answer | **2.57** |

- **The RAM cache is the large one.** O_DIRECT reads the drives fastest but had given up the page cache's share. The loader now keeps the slabs of the experts it loaded last in pinned host memory and uploads straight from there on a repeat: 45 % of loads read nothing. Every 32 GiB of cache is worth about 0.2 tok/s, and 96 GiB is what this 128 GB machine can pin.
- **Both cards at once** halves an expert's upload (1.86 → 0.95 ms) but gains only 2 %: the uploads were already overlapped with the reads.
- **io_uring did not pay** in either of two designs (−0.5 to −4.7 %). The pool of 32 blocking reader threads finishes a layer's loads one after another, which keeps their uploads spread out; that order turned out to matter more than how the reads are issued.
- **A 1,024-token answer now takes 6.6 minutes of generation,** against about 24 minutes in October. A token is 393 ms: 69 layers × 5.3 ms of stall plus ~27 ms of compute.
- **The PCIe links are the wall now.** About 100 MB a layer crosses two x8 links, some 4 ms of the 5.3 ms stall, and the drives sit at 40 % of what they can deliver. What is left changes the output (more cache slots by shrinking the always-loaded weights, or a reasoning budget) or needs more RAM.

## Update 2026-11-28, late: the DFlash drafter slows it

The model's repository ships a DFlash drafter (4.9 GB, five blocks, a block of 8 tokens). It runs on this setup: with 16 cache slots the streamed model can verify two tokens in one pass, the drafter sits on the CPU, and `llama-server` needs its stack limit lifted (the two-card split recurses deeply when the graph is rebuilt). Step 14 in `README.md`.

| | generation tok/s |
|---|---|
| no drafter, 16 slots | 2.50 |
| DFlash, 1 drafted token a step | 2.23 (−11 %) |
| DFlash, up to 3 | 1.95 (−22 %) |
| DFlash, up to 7 | 1.40 (−44 %) |

- The drafter is good: 85 % of its first tokens are accepted.
- It cannot pay here because a token's cost is loading its experts, and that does not batch: a pass that verifies two tokens takes 1.95 times as long as a pass with one. A perfect, free drafter would gain 2.7 %.
- Every wrong draft is a wasted expert load: 9 % more loads at one drafted token, 71 % more at seven.
- An independent drafter on the card does worse (step 15): Qwen3-0.6B, which shares MiMo's tokenizer, has 57 % of its drafts accepted and costs 15 % at one drafted token, 65 % at seven. Held to guesses it is 95 % sure of it still loses 2.8 %. Qwen 3.5 cannot be used: its vocabulary is a different one.

## Update 2026-11-29: reading ahead of the routing

A host profile (`perf`, step 17) showed nothing in software in the way: a token's 401 ms is 367 ms waiting for expert loads, 24 ms of the cards computing and 6 ms of llama.cpp's own code. But the drives' readers had nothing queued for 29 % of a token, because a layer's loads cannot start until the layer before it has run.

Step 18 uses that time. The next layer's router, applied to the current layer's input, names 74 % of the next layer's eight experts a layer early. The loader reads the likeliest ones that are cached nowhere into its RAM cache while the current layer is still loading (`patch_prefetch.py`). A wrong guess only wastes a read, so the output is unchanged.

| same morning, same window | generation tok/s |
|---|---|
| the best configuration so far | 2.46 |
| reading ahead, 1 guess a layer | 2.57 (+4.7 %) |
| reading ahead, 2 guesses a layer | 2.58 (+5.0 %) |

- 71–78 % of the guesses are used, and the RAM cache's share of loads rises from 44 % to 67 %.
- The gain is smaller than the cache's share suggests because the uploads to the two cards are now the limit: each layer still sends 100 MB over the links.
- A benchmark without the model (step 19) put a number on that limit: the two PCIe 4.0 x8 links carry 11.3 and 12.0 GB/s from pinned memory in any copy pattern, not the 14 the wire allows, and the loader's pattern already reaches 98 % of it. Queueing each card's copies separately was built and is level.
- The whole machine was about 3 % slower that morning than the night before (2.46 against 2.54 for the same configuration, cause unknown), so the table's numbers are lower than the headline's while the comparison inside it holds.

## Update 2026-11-29, afternoon: the IOMMU

The last two levers lay under the software and needed root (step 20). A copy benchmark without the model (step 19) had shown that no way of issuing the copies gets the two PCIe links past 11.3 and 12.0 GB/s. Two settings were left: the size of the cards' read requests, and the IOMMU, which translated the address of every transfer of every card and drive.

| | generation tok/s |
|---|---|
| the best configuration, IOMMU translating (the default) | 2.57 |
| the cards' read requests 4096 bytes instead of 512 | no change in the copy benchmark |
| `iommu.passthrough=1` on the kernel's command line | **2.92** (2.93 over 1,024 tokens) |

- The gain is on the drives: the stripe alone reads at 17.9 GB/s instead of 15.7 with the same 32 readers. With translation on, every 128 KiB read had its pages mapped into the IOMMU for that one read.
- The links gained 1.3 %. The stall of a layer is now 4.44 ms, within 0.12 ms of what the slower card's link allows for the layer's 100 MB.
- That slower card is the one a remote-desktop session captures the screen from: with a session connected its link carries 3.6 % less.
- The parameter removes the IOMMU's protection against a device reading or writing memory it should not; it is a setting for a machine one trusts the devices of.

## Hardware

| part | details |
|---|---|
| GPUs | 2 × RTX 3090, 24 GB each, NVLink. PCIe 4.0 x8 each. |
| CPU | i9-13900KF, capped at 253 W / 5.5 GHz by `cpu-limits.service` |
| RAM | 128 GB; about 100 GB is usable as page cache |
| model drive | WD SN850X 4 TB, PCIe 4.0 x4 on CPU lanes, 6.9 GB/s reads (measured) |
| second drive | WD SN850X 2 TB boot drive, PCIe 4.0 x4 via the chipset, 6.9 GB/s |
| third drive (from 2026-11-13) | WD SN850X 4 TB, PCIe 4.0 x4 via the chipset, 6.9 GB/s; one partition is a member of the `/mnt/stream` RAID0 with a partition of the boot drive (13.8 GB/s read with `fio`) |
| since 2026-11-28 17:57 | the stripe has a third member on the first 4 TB drive (CPU lanes), and `~/models` lives on the second 4 TB drive |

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
- **Output is not always bit-exact.** With misses it can be exact: on CUDA layer split, a 24-slot OLMoE cache matched the baseline in every I/O setting. When a batch runs in waves, the wave outputs are summed in a different order, and a greedy generation eventually flips a token. The unmerged PR does this too (validated on OLMoE; see `README.md`).
- **A cache holding every expert is not streaming.** The PR then switches streaming off and loads normally, so such a run is only a control.
- **One context per model.**
- **Tensor split (`-sm tensor`) needs a patch.** The PR's cache tensors do not match the split rules by name, and the load aborts. `patch_tensor_split.py` adds two hunks in `llama-model.cpp`; with them, streaming under tensor split is exact (gpt-oss-20b gate, step 6 in `README.md`).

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
- **The drive read is the largest term, read through a narrow pattern.**
  - The PR runs one I/O job per miss. The job reads the expert's three weights (~6.7 MB each) with buffered `pread`s and uploads each with a synchronous copy, one after another.
  - Five cold 20 MB experts read that way arrive at 4.8 GB/s (`readpath_bench.py`, step 7 in `README.md`), not the drive's 6.9.
  - At that rate a layer's ~65 MB from the drive takes ~13.5 ms of the ~17 ms stall. The uploads and the remap make up the rest.
  - The drive averages half its ceiling over the run because it idles while the router runs and while the RAM-served misses and uploads finish.
- **Not the PCIe links (measured, step 6).** Tensor split puts half of every expert on each card, so both links upload at once at ~3 GB/s each, instead of one at a time at ~6 GB/s. The stall (17.3 vs 17.0 ms) and the speed (0.82 tok/s both) did not move.
- **Not the I/O thread count (measured, step 5).** 8 threads gives +6 % over 4 (0.82 tok/s), and 16 adds nothing. A layer only has ~5 misses to read at once.
- **Levers, in order of cost** (projections, not measured):
  1. **Done, measured (step 8):** chunked parallel reads, still buffered, so the page-cache tier stays. Reads got 23 % faster. Under layer split the uploads then queue on one card (+9 % net). Under tensor split they do not (+26 %, **0.98 tok/s**, a 14.4 ms stall).
  2. **Done, measured (step 9):** pinned staging (uploads 4.0 → 2.5 ms per load, +10 %), plus upload overlap (+2 %). Together **1.10 tok/s**, a 12.8 ms stall. That is short of the ~1.3 projected, because overlap cannot speed up the drive that all of a layer's loads share.
  3. **Done, measured (step 10):** a second drive without RAID. `resplit_by_tensor.py` puts every layer's `ffn_down_exps` (177 GB) on the boot drive, so each load reads 2/3 from one drive and 1/3 from the other at once. That gave +23 % over the same-window control: **1.28 tok/s**, a 10.9 ms stall.
  4. RAID0 would split every read in half rather than 2:1. That is projected at ~1.6 tok/s, but it needs equal ~300 GB partitions on both drives.
  - `--moe-stream-direct` alone does not help. It reads at 6.5 GB/s but bypasses the page cache, which serves 38 % of misses, so every byte comes from the drive.
- **The hard ceiling:** ~7 GB per token must cross PCIe 4.0 x8.
  - Under layer split the cards take turns at ~12 GB/s: ~0.6 s per token, **about 1.7 tok/s**.
  - Under tensor split both links carry it at once: **about 3 tok/s**.
  - Both hold unless the hit rate rises. Tensor split raises the ceiling, but it is not the binding constraint yet.
- **The hit rate is capped by VRAM.** 16 slots is 4 % of a layer's experts. The page cache, holding a fifth of the experts, served 38 % of the misses, so expert popularity is skewed.

Answer length (decisive for usefulness): at temperature 0 the 1,023 tokens were **all reasoning**. The model had not reached its final answer after ~22 minutes. The reasoning was strong:
- calcite: ν1 1086 (A1g), ν4 712 (Eg), 282/155 lattice modes (Eg), ν2 IR-only near 875, ν3 near 1430;
- aragonite: ν4 split into a 705/701 doublet by factor-group splitting (Z = 4, Pmcn);
- aragonite lattice modes near 206/155 against calcite's 282/155;
- densities 2.93 against 2.71 g/cm³, uniaxial against biaxial optics, and aragonite inverting to calcite near 400 °C.

A complete answer from this reasoning model is more than 1,000 tokens. At the PR's 0.8 tok/s that is **more than 20 minutes per question**. At the patched two-drive 1.28 tok/s it is about 13 minutes.

**Where the limits stand on 2026-12-01** (steps 42–46; the October analysis above is kept as it was):
- **Generation, exact (3.45 tok/s):** each token still moves about 344 experts' halves over each card's PCIe 4.0 x8 link, 268 ms at the links' measured 11.3–12 GB/s against 290 ms a token: 93 % of that floor. Only fewer bytes (more slots, a lean, a smaller expert format) or a wider link would move it.
- **Generation, leaned (about 8.1–8.6 tok/s at a lean of 1):** about 130 loads, 102 ms of link time against 115–123 ms a token.
- **Prompt reading:** bound by its loads; a micro-batch sweeps a layer's experts once, so the read speeds up with the micro-batch: 25 tok/s at 512 tokens, 93 at 4,096 (12 slots) for a 6,144-token prompt. The next lever for long prompts is to read a whole prompt one layer at a time, every expert loaded once a layer for the whole prompt, with the activations between layers parked in host memory (proposed, not built): a 6,144-token prompt would then cost one sweep of the experts, about 20 s of link time, instead of two sweeps at 4,096 (micro-batches of 4,096 and 2,048) or twelve at 512.
- **With nothing to load** (experts frozen): 31–33 ms a token, the cards' own work (reading the always-loaded weights and the resident experts once a token, 140 exchanges between the cards). Moving the routing onto the cards (step 44) does not change it: the host round trips were already about 16 µs a layer.

## Next: is it useful?

The question is not tokens/s but **quality per wall-clock**.

Proposed head-to-head: MiMo-V2.6-Pro here against Qwen 3.8 Flash on the Mac.
- The same prompts, from the corpus's own hard cases: identification from bands, polymorph discrimination, derived values from tables.
- Blind-judged, as in `blind-tier-judging-procedure`.
- Wall-clock recorded per answer.

What would make the 1T model worth it: answers the smaller model gets wrong or cannot reach, not a small average gain.

Levers not yet pulled:
- Done 2026-11-28: RAID0 over two drives, then over three (see the updates above).
- A REAP-pruned Pro, with fewer experts, giving a smaller file and fewer misses.
- Done 2026-11-28: speculative decoding with the shipped DFlash drafter. It runs (two tokens can be verified in a pass at 16 slots), and it slows the model by 8–44 %: see the DFlash note above.

## Reproduce

1. Build. The tree is upstream llama.cpp `23deec025` plus one patch, `moe_stream_tree/stream_23deec025.patch`
   (captured from the live tree on 2026-12-10; `moe_stream_tree/README.md` says how and what was checked):
   ```
   git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp && git checkout 23deec025
   git apply <repo>/dev/moe_stream/moe_stream_tree/stream_23deec025.patch
   cmake -B build -G Ninja -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DCMAKE_BUILD_TYPE=Release
   cmake --build build --target llama-server llama-completion
   ```
   What the patch holds, by the script that first wrote each part into the tree (the scripts were removed on
   2026-12-10; git history has them, last at `48e9cafb`) and the switch that turns it on:
   ```
   patch_tensor_split.py   # only needed for -sm tensor
   patch_chunked_reads.py  # LLAMA_MOE_STREAM_READ_CHUNK_KB=2048 turns it on
   patch_upload_overlap.py # LLAMA_MOE_STREAM_OVERLAP=1, LLAMA_MOE_STREAM_PINNED=1
   patch_fadvise_random.py # LLAMA_MOE_STREAM_FADV_RANDOM=1: no kernel read-ahead (needed on the stripe)
   patch_direct_chunked.py # LLAMA_MOE_STREAM_DIRECT_CHUNKED=1: chunks and pinned staging under O_DIRECT
   patch_parallel_upload.py # GGML_META_PARALLEL_SET=1: a split slab goes to both GPUs at once
   patch_ram_cache.py      # LLAMA_MOE_STREAM_RAM_CACHE_GB=<n>: the loader's own RAM cache of expert slabs
   patch_uring.py          # LLAMA_MOE_STREAM_URING=1 (did not pay; needs -DLLAMA_MOE_STREAM_URING_ROOT=...)
   patch_uring_fifo.py     # LLAMA_MOE_STREAM_URING=2 (level with the reader pool at best)
   patch_prefetch.py       # LLAMA_MOE_STREAM_PREFETCH=<m>: read m guesses a layer ahead of the routing
   patch_upload_ahead.py   # LLAMA_MOE_STREAM_UPLOAD_AHEAD=<n>: load the next layer's guesses while the cards compute
   patch_route_lean.py     # LLAMA_MOE_STREAM_ROUTE_LEAN / _LOOKAHEAD_LEAN=<logits> (NOT exact)
   patch_packed.py         # LLAMA_MOE_STREAM_PACKED=<pack dir>: packed experts, decoded on the cards
   patch_hint_onecopy.py   # LLAMA_MOE_STREAM_HINT_ONECOPY=1: routing and guesses in one copy
   patch_hint_topk.py      # LLAMA_MOE_STREAM_HINT_TOPK=1: the guesses by a one-warp top-k
   patch_meta_graph_cache.py # GGML_META_GRAPH_CACHE=1: the two-card backend keeps every split's subgraphs
   patch_guess_slot.py     # LLAMA_MOE_STREAM_GUESS_SLOT=1: one slot a layer for the upload-ahead's guess
   patch_skip_waves.py     # LLAMA_MOE_STREAM_SKIP_WAVES=1: large micro-batches in waves that skip, for reading prompts
   patch_wave_reads.py     # LLAMA_MOE_STREAM_WAVE_CHUNK_KB / _WAVE_AHEAD / _WAVE_NOCACHE: the waves' reads
   patch_wave_sumk.py      # LLAMA_MOE_STREAM_WAVE_SUMK=1: each wave weights and sums its pairs before the cards exchange them
   patch_wave_defer.py     # LLAMA_MOE_STREAM_WAVE_DEFER=1: a layer's waves stay partial on each card, one exchange a layer
   patch_gpu_route.py      # LLAMA_MOE_STREAM_GPU_ROUTE=1: the routing on the cards through a pinned mailbox; needs
                                                 #   CUDA_MODULE_LOADING=EAGER GGML_CUDA_DISABLE_GRAPHS=1 CUDA_DEVICE_MAX_CONNECTIONS=32
   patch_gpu_waves.py      # LLAMA_MOE_STREAM_GPU_WAVES=1: the batched read's waves through the same mailbox
   patch_route_poll.py     # GGML_MOE_ROUTE_POLL_NS=<ns>: how often the routing kernel reads the mailbox (diagnosis)
   patch_route_prepare.py  # with the routing on the cards, the loader's workers and decode resources made up front
   ```
2. Download, about 3 h at 50 MB/s:
   ```
   hf download ggml-org/MiMo-V2.6-Pro-RL-GGUF --include "MiMo-V2.6-Pro-RL-MXFP4-*" \
       --local-dir ~/models/moe_stream/mimo-v2.6-pro-rl
   cd llmvp && .venv/bin/python -u llmvp.py --pack-experts --model ~/models/moe_stream/mimo-v2.6-pro-rl \
       --out /mnt/stream/mimo-v2.6-pro-rl-pack3   # the packed experts (format 3)
   ```
3. Run. First pause the mission and stop LLMVP so the GPUs are free. Then:
   ```
   python dev/moe_stream/run_mimo.py --slots 8,12,16
   python dev/moe_stream/measure_mimo.py --slots 16
   python dev/moe_stream/resplit_by_tensor.py <part 1> --out-dir <dir on drive A> --moved-dir <dir on drive B> --name <name>
   python dev/moe_stream/measure_mimo.py --model <the split's part 1> --slots 16 --io-threads 8 --sm tensor \
       --read-chunk-kb 2048 --overlap --pinned   # October's best config
   python dev/moe_stream/stripe_window.py --order stripe@dchunk=1@chunk=128@pup=1@ram=96@slots=17   # the best config before the read-ahead (2.54 tok/s)
   python dev/moe_stream/stripe_window.py --order stripe@dchunk=1@chunk=128@pup=1@ram=96@slots=17@pf=2   # with the read-ahead (2.92 tok/s when the kernel runs with iommu.passthrough=1)
   python dev/moe_stream/stripe_window.py --order stripe@dchunk=1@chunk=128@pup=1@ram=96@slots=17@pf=2@ua=1@pack=3@onecopy=1@topk=1@gcache=1   # the best exact config (3.45 tok/s)
   python dev/moe_stream/stripe_window.py --order stripe@dchunk=1@chunk=128@pup=1@ram=96@slots=17@pf=2@ua=1@pack=3@onecopy=1@topk=1@gcache=1@lean=0.5@lalean=0.5   # NOT exact (about 6 tok/s)
   python dev/moe_stream/stripe_window.py --order stripe@dchunk=1@chunk=128@pup=1@ram=96@pf=2@ua=1@pack=3@onecopy=1@topk=1@gcache=1@ctx=4096@slots=18@gslot=1@lean=1@lalean=1   # NOT exact, the fastest leaned (8.6 tok/s)
   python dev/moe_stream/lean_quality.py --text <text> --label <name> --leans 0.5,0.8,1   # what a lean costs in perplexity against exact
   python dev/moe_stream/lean_knee.py --speed results/stripe_window_20261130_045724.json   # step 33's table
   python dev/moe_stream/stripe_window.py --order stripe@dchunk=1@chunk=128             # the same without the RAM cache (1.85)
   python dev/moe_stream/stripe_window.py --free-cache --order stripe@fadv=1@chunk=512   # the best buffered config
   python dev/moe_stream/stripe_window.py --free-cache   # one drive, the split and the stripe in one window
   ```

Files in `dev/moe_stream/`:
- `README.md`: lab notes, steps 1–46.
- `diskbench.py`, `validate_olmoe.py`, `run_mimo.py`, `measure_mimo.py`, `readpath_bench.py`, `resolve_merge.py`, `patch_tensor_split.py`, `patch_chunked_reads.py`, `patch_upload_overlap.py`, `resplit_by_tensor.py`.
- Since 2026-11-28: `stripe_window.py` (arms in one window), `readahead_bench.py` (read-ahead and three-drive read bench, CPU only), `patch_fadvise_random.py`, `patch_direct_chunked.py`, `patch_parallel_upload.py`, `patch_ram_cache.py`, `patch_uring.py`, `patch_uring_fifo.py`.
- Since 2026-11-29: `link_sampler.py`, `perf_profile.py` (the host profile), `patch_log_routing.py` and `routing_predict.py` (how well the routing can be guessed), `patch_prefetch.py` (reading ahead), `upload_bench.cpp` / `.py` (the copy benchmark), `patch_stall_split.py`, `patch_deferred_upload.py`, `reboot/` (the scripts and checklist of the restart), `patch_upload_ahead.py`, `patch_route_lean.py`, `lean_quality.py`, `patch_packed.py`, `moe_pack.cpp` / `moe_pack.py` (the packer; since 2026-12-03 `llmvp/onboarding/moe_pack.cpp` and `expert_pack.py`, run as `llmvp.py --pack-experts`), `unpack_bench*.cu`, `entropy_bounds.py`, `nvcomp_bench.cu` / `.py`, `slot_sim.py`, `slot_policy.py`, `cache_aware_sim.py`.
- Since 2026-11-30: `format3_sizes.py`, `pack_probe.py` (step 31), `lean_knee.py` (step 33), `dip_check.py` (step 35), `hint_variants.py`, `patch_hint_onecopy.py`, `patch_hint_topk.py`, `patch_meta_graph_cache.py`, and for diagnosis only `patch_hint_diag.py`, `patch_meta_timing.py`, `patch_argsort_shared.py`, `argsort_bench.cu` (step 36), `patch_guess_slot.py` (step 37), `measure_followup.py` (step 38), `patch_skip_waves.py` (step 39), `patch_wave_reads.py`, `patch_wave_sumk.py` (step 41).
- Since 2026-12-01: `followup_table.py` (a follow-up window's table and chat-turn times, step 42), `patch_wave_defer.py` (step 43), `patch_gpu_route.py`, `spin_test.cu`, `spin_test2.cu` (step 44: the routing on the cards and the deadlocks it met), `patch_gpu_waves.py`, `patch_route_prepare.py` (step 45), `patch_route_poll.py` (step 44's diagnosis); `measure_mimo.py --batch` (step 46).
- `results/`.

## The box's MiMo moves to the newer streaming tree (2026-12-11)

The operator (2026-12-10): "Delete the patch scripts and move Mimo to the newer tree. The power can be used
overnight without contention." Until now the box's `mimo-v2.6-pro` ran on the `moe-stream` bundle (the October
tree, upstream `23deec025`); GLM-5.3 and the Mac's MiMo ran on `moe-stream-ds41` (upstream `e5cd6e34b`,
`ds41_port/`). Since 2026-12-11 `mimo-v2.6-pro` (and its two lean variants, which extend it) name
`moe-stream-ds41`. Everything below is in `results/mimo_ds41_move_20261210/` (`run.sh`, `postfix.sh`, the logs).

**The gate.** `llmvp.py --stream-gate` on each tree: ouro_llama over the bundle writes the same 128 tokens as that
tree's own `llama-completion`. Identical on both, before and after the fix below.

**Across the trees it is a llama.cpp bump, not an identity.** The new tree's logits against the old tree's as the
base (`llama-perplexity`, the production environment, 15 slots, two chunks of 512): KLD 0.0064 ± 0.0007, the same
top token on 96.5 %, perplexity 2.2799 against 2.2828. The old tree against itself: KLD 0.000001. The two trees'
greedy texts agree for 127 characters and then take another near-tie. `ds41_port/README.md` measured each tree
against a resident model on Qwen3-30B and found the new one the closer of the two (0.0019 against 0.0048).

**Speed, through LLMVP's real backend** (12 slots, 114,688 context, three turns of 256 tokens, writing speed in
tok/s, two rounds; these are below step 43's figures because of the geometry, not the tree):

| | old bundle | new bundle | new bundle with the lock |
|---|---|---|---|
| exact | 2.86 / 2.87 | 2.83 / 2.86 | 2.87 / 2.86 |
| lean 0.5 | 4.33 / 4.41 | crash / 4.57 | 4.60 / 4.52 |
| lean 1 | 5.85 / 5.74 | 5.75 / 5.80 | 5.98 / 5.74 |

**A race in the two-card backend, found by the move.** One lean-0.5 arm on the new bundle died with a segfault
inside libstdc++ 54 s in, at the start of the persona head's read. Repeated under gdb with busy loops beside it,
the same boot aborted once more: `ggml-backend-meta.cpp:655: unsupported mul_mat split states: node=ffn_moe_up-65
src0=blk.65.ffn_up_exps.weight.stream_cache axis=0 ...` (`crash_before_fix_abort.log`). Two of 37 boots. The
backend keeps a `std::map` of each tensor's split state with no lock; at a model's first prompt read the decode
thread fills it while the loader's upload threads look their tensors up in it, so an entry is read half-written
(the abort) or after a `clear()` (the segfault). The October tree has the same code and has never shown it; why
the window is wider in the new tree was not found. Fixed in the tree (`270bef8c9`: one recursive lock around the
lookup), bundle rebuilt, patch regenerated. With the lock: the gate identical, the logits against the old tree
exactly as before it (KLD 0.006389, 96.471 %), speed as in the table, and **0 crashes in 60 boots** of the same
hunt (66 with the speed arms).

**Not done.** GLM-5.3 serves from the rebuilt bundle and was not booted on it (its config is layer split and
does not run the two-card backend). The Mac's tree is the patch as of `bbe556fae`, without the lock (one device:
no two-card backend). The October tree, its bundle and its gate evidence are kept; nothing serves from them.

## The Mac (2026-12-09)

MiMo streams on the Mac's Metal backend from the same tree: exact 1.42 tok/s, lean 0.5 2.75, lean 1 4.11, lean 2
5.29 at 60 slots (41–50 % of this box's record). There the SSD is the wall, the cache lives in slots, and the copy
into a slot is nearly free. The record is `mac_port/README.md`.

