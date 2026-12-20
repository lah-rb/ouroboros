# MoE streaming on upstream e5cd6e34b, for DeepSeek-V4.1-Flash-1017 (2026-12-04)

The operator (2026-12-04): "Go ahead and remove the leftovers then start onboarding the streaming model."

`deepseek41` (DeepSeek-V4.1) is not in the live streaming tree. That tree is `~/build/moe_stream/llama.cpp`: upstream as of 10-15 plus our patch, held as an uncommitted merge, and it builds every MiMo binary in use. The streaming patch was therefore ported onto upstream `e5cd6e34b` (12-01, the same commit as the fleet's `~/build/ouro_trees/upstream-b12902`), in a separate tree. The live tree was not touched.

- **Tree:** `~/build/moe_stream_ds41/llama.cpp`, branch `ds41-stream`, commit `da28b2a61`.
  - `9604b56f1` (2026-12-04): the port, for DeepSeek-V4.1.
  - `880ab168c` and `b1e9d6554` (2026-12-06, GLM-5.3-Flash, `../glm53_port/README.md`): the routing lean's hook in `glm5-next.cpp`, and graph reuse for the K-only attention input under a unified cache.
  - `5616842ae` and `6c8135327` (2026-12-07, GLM-5.3 full, `../glm53_full_port/README.md`): tensor split for `glm-dsa`, and graph reuse for its K-only attention input.
  - `bbe556fae` (2026-12-09, the Mac's Metal build, `../mac_port/README.md`): the packed experts' open flag is portable (macOS has no `O_DIRECT`). No change to a Linux build.
  - `270bef8c9` (2026-12-11, moving the box's MiMo onto this tree, `../results/mimo_ds41_move_20261210/`): the two-card backend's split-state cache (`ggml-backend-meta.cpp`, `split_state_cache`) is taken under a lock. The loader's upload threads and the decode thread raced on it at a model's first prompt read under tensor split: an entry read half-written aborts ("unsupported mul_mat split states ... axis=0"), one read after a `clear()` segfaults inside libstdc++. 2 of 37 boots of MiMo-V2.6-Pro before the lock. The October tree has the same unlocked cache and has not shown it. Layer-split configs (GLM-5.3) and one-device builds (the Mac) do not run this code.
  - `5845af244` and `da28b2a61` (2026-12-17, Inkling 2 Small, `../inkling2_port/README.md`): a streamed weight of a type with a separate scale (NVFP4) carries a per-slot scale, a layer that computes with another layer's weights streams as that layer, and `inkling2.cpp` calls the loader's hook. No change for a model without scaled experts (MiMo-V2.6-Pro against its 12-10 logits: KLD 0.000000).
  - `255641509` (2026-12-18, DeepSeek-V4.1-Flash-1214's turn checkpoints, below): `llama_memory_update` in `src/llama-ext.h` applies the memory module's pending updates without a decode. llama.cpp performs a sequence copy between two streams of a cache at its next decode, and the dsv4 cache zeroes a removed sequence's compressed rows at once, so a copy whose source was cleared straight after it took zeros. The shim calls it after every sequence copy and reports capability `seq_cp_applied` (shim 0.4.0). Within one stream nothing is queued and the call is a status check: MiMo-V2.6-Pro's stream gate on the rebuilt bundle reads IDENTICAL over 64 tokens.
  - `66c7a780f` (2026-12-19, DeepSeek-V4.1-Flash-1214's session levels, "A session changes level" below): the dsv4 cache copies a sequence's TAIL onto another (`seq_cp` with `p0 > 0`, `p1 < 0`: the destination keeps `[0, p0)`, the source's cells from `p0` on come above it), and `llama_memory_seq_cp_tail_ok` in `src/llama-ext.h` says when that is sound (the destination ends at `p0 - 1`, the source reaches at least one raw window past `p0`, no rollback is pending, no stream copy is queued). Any other ranged copy is still an assertion. The shim reports capability `seq_cp_tail` (shim 0.5.0). No other cache is touched.
- **The patch:** `stream_e5cd6e34b.patch` (38 files, +4,905). It reproduces the tree from upstream `e5cd6e34b`; the Mac's tree is that commit plus this patch as of `bbe556fae` (it lacks the 12-11 lock, which its one-device build does not need).
- **How it was made:**
  - The October streaming diff (`git diff MERGE_HEAD` of the live tree: 27 files, +4,463) was applied 3-way. 19 files applied cleanly; 26 hunks in 8 files were resolved by hand.
  - `llama-graph.{h,cpp}` was rebuilt from upstream's clean files by `port_graph.py`, which inserts `stream_block.cpp`, `waves_block.cpp` and `hint_block.cpp`. The later fixes below are only in the patch.
- **Build:** the live tree's flags: CUDA sm_86, Release, shared libraries, no curl and no tests, io_uring off.

## What upstream changed under us, and what the port does about it

- **Upstream's own expert cache.** Upstream now has a GPU cache for experts kept in host RAM (#29887, #30966; `--moe-cache-mib`) and runs the expert GEMMs through `build_experts(cur, ids, mm_ids, cached)`.
  - Streaming plugs in as `mm_ids` = the slot ids, `cached = false`. Upstream already keeps the GEMM ids separate from the bias/scale ids, so our `ids_scale` argument is gone.
  - Streaming aborts if the same layer is also in the host cache.
  - Streaming aborted on experts with separate weight or input scale tensors: the fused GEMM indexes those with the slot ids, and MXFP4 experts have none. Since `5845af244` a per-expert weight scale is carried per slot; an input scale still aborts.
- **SKIP_WAVES flag slot.** The flag used `MUL_MAT_ID` op_params[0]. Upstream now keeps the accumulator precision in slot 0 and src1's in slot 3, so the flag moves to `GGML_MOE_SKIP_WAVES_PARAM = 8`, defined in `ggml-moe-route.h`.
- **Down bias and post-expert norm.** Upstream applies both after the per-expert pipeline. WAVE_SUMK returns the weighted wave sum early, so it now falls back to the plain wave sum on a model that has either.
- **Loader flag.** `TENSOR_STREAMED` is bit 7; upstream took bit 6 for `TENSOR_NO_SCALE`.
- **Buffer helpers.** `weight_buft_supported` and `select_weight_buft` take upstream's new `scale_meta` argument, and stay non-static for our slot tensors.
- **Node budget.** `graph_max_nodes()` lost its token-count argument; the wave bound uses `cparams.n_ubatch`.
- **deepseek41 hook.** `deepseek41.cpp` calls `build_moe_stream_hint(cur, nullptr, nullptr, il)` so the routing lean gets its input. The read-ahead stays off: with hyper-connections, the next router's input is not the normed residual.
- **Lazy tensors and mmap.** Upstream reads lazy tensors (DeepSeek-V4.1's 197 GB Engram) through mmap; streaming used to turn mmap off.
  - When lazy mode is on, streaming now keeps mmap, mapped without prefetch.
  - Neither the lazy table nor the streamed experts is faulted in.

## Regressions found by the gate and fixed

1. **MMQ tile specs (illegal memory access, SKIP_WAVES prefill).** Upstream's ids helper counts a −1 id below every expert, so the first n_skipped columns belong to no expert. The new tile kernel then reads tile specs that were never written. They are now zeroed under the flag, and a zeroed spec has `col_low == col_high`, which the kernel skips.
2. **Wave-tag walk ran out of budget.** The walk that tags a wave's GEMMs follows sources from the down GEMM, 64 steps at most. A biased model's `ADD_ID` reads the router ids, so the walk spent its budget in the router graph and never reached the gate/up GEMMs. It now stops at the router ids, the wave ids and leaves, with 256 steps.
3. **Fused gate/up/GLU MMQ (illegal memory access).** Upstream's fusion pass calls MMQ with the GLU node as `dst`, which carried no flag. The flag is now copied from the up GEMM.

## The exactness gate

Each run compares streamed logits against resident logits on the same 1,536-token text (`llama-perplexity --kl-divergence`). Exact means KLD 0 and 100 % same top token. "prod" is the MiMo config's streaming environment (SKIP_WAVES, WAVE_SUMK, WAVE_DEFER and the rest). Gate scripts: `gate.sh`, `gate_qwen.sh`.

**Qwen3-30B-A3B Q4_K_M** (128 experts, 8 used, no expert biases, like MiMo and DeepSeek):

| test | new tree | old tree |
|---|---|---|
| decode `-ub 1`, 16 slots, tensor and layer split | exact | exact |
| `-ub 4`, 32 slots, tensor and layer split | exact | exact |
| prefill `-ub 512`, 32 slots, prod, layer split | KLD 0.0019, 98.6 % | KLD 0.0048, 98.0 % |
| prefill `-ub 512`, 32 slots, prod, tensor split | KLD 0.0020, 98.4 % | KLD 0.0037, 98.2 % |
| prefill `-ub 512`, SKIP_WAVES only, layer split | **exact** | — |
| prefill `-ub 512`, SKIP_WAVES only, tensor split | KLD 0.0024 | — |

- The prefill residual is WAVE_SUMK's (and, under tensor split, the wave sums') different order of addition. It is half the old tree's, and a tenth of the NCCL reordering step 27 found harmless on MiMo (KLD 0.020).

**gpt-oss-20b MXFP4** (32 experts, top-4, expert biases):

| test | result |
|---|---|
| decode, both splits | exact |
| prefill `-ub 512`, waves, layer split (plain and prod) | exact |
| `-ub 4`, tensor split | KLD 0.0023, deterministic (repeats identical) |
| prefill `-ub 512`, prod, tensor split | KLD 0.377 |

- **What stays open (biased models under tensor split only):** upstream's two-card backend delays the AllReduce through a recognised MoE tail that includes the split bias, and a streamed graph changes where it lands.
- Plain masked waves under tensor split were wrong in the old tree too (KLD 1.74). Production never used them.
- MiMo and DeepSeek have no expert biases.

## DeepSeek-V4.1-Flash-1017 itself

- **Weights:** unsloth UD-Q8_K_XL, sha256-verified, in `/mnt/rockolmo2/deepseek-v4.1-flash-1017/UD-Q8_K_XL/`.
  - Experts: 288.8 GB MXFP4 (40 MoE layers × 384, 6 used). These are the QAT's own bits.
  - Engram: 202.8 GB. Dense: 16.2 GB BF16.
- **Engram type collision:**
  - unsloth's PR made GGML type 43 MXFP8: one E8M0 scale byte, then 32 E4M3 values. That matches rows 0–3 of the official checkpoint byte for byte.
  - Upstream gave 43 to plain F8_E4M3 and has no MXFP8, so it refuses the shard.
  - `../ds41_engram_bf16.py` rewrote it losslessly as BF16, the form upstream's own converter writes: 393.2 GB in 247 s, with 64 sampled blocks checked.
  - The set to load is `/mnt/rockolmo2/deepseek-v4.1-flash-1017/split-bf16engram/`: the new shard 8 plus symlinks to the other eight.
- **Pack:** `llmvp.py --pack-experts` (with `MOE_STREAM_TREE` pointing at this tree, whose gguf-py knows type 43) → `/mnt/stream/deepseek-v4.1-flash-1017-pack3`. 262.9 GB, 0.9105 of raw, 40 layers in 3.3 min.
- **First run** (`smoke.sh`):
  - 24 slots, 4,096 context, tensor split, prod environment with the pack.
  - 64 greedy tokens, coherent: the plain prompt read as a quiz and was continued as one.
  - Generation 11.3 tok/s, cold.

## DeepSeek-V4.1-Flash-1214 (2026-12-18): the weights and the CPU steps

The operator: "Deepseek released another version of v4.1 flash (1214), it scores class leading intelligence at the cost of tokens at max thinking. It might be worth seeing if its character has improved for Ouroboros too". Then: "can you start the deepseek download and any needed pre-run steps like compression?" Nothing here needed a change to the tree. Config: `llmvp/configs/deepseek-v4.1-flash-1214/deepseek-v4.1-flash-1214.yaml`.

- **Headers, read before the pull.** Architecture `deepseek41` with 1017's geometry: 40 MoE layers × 384 experts, 6 used, 18.8 MB an expert, 288.8 GB of experts, the same Engram table shape, 129,280 tokens.
- **Weights:** unsloth UD-Q8_K_XL, the build 1017 ran from, 508.4 GB in 9 parts, every part sha256-verified, in `/mnt/rockolmo2/deepseek-v4.1-flash-1214/UD-Q8_K_XL/`. No token sent.
- **Template.** The GGUF's template (19,061 characters) is not the banked 1017 one (17,565). The two render identically on 80 of 85 cases (five conversations, seventeen settings: integer efforts, chat mode, the default). The five that differ are the named level "medium", 62 in 1017 and 75 here, which LLMVP never writes: family `deepseek41` renders the effort as its integer. The family stands as banked.
- **Engram:** rewritten to BF16 as for 1017 (`../ds41_engram_bf16.py`, restored from history): 202.76 GB in, 393.23 GB out, 685 s on four workers, 64 sampled blocks match. The set to load is `split-bf16engram/`: the new part 8 beside links to the other eight.
- **Pack:** `llmvp.py --pack-experts --model <split-bf16engram> --out /mnt/stream/deepseek-v4.1-flash-1214-pack3 --threads 24`: 40 layers, 288.8 GB raw, 263.9 GB packed (0.9139; 1017 packed to 0.9105), 3.3 minutes. `--model` is the DIRECTORY of the split; given its first part the packer found no expert and died on a division by zero, which is now a refusal with the reason (`llmvp/tests/test_expert_pack.py`).

### Two things that went wrong, neither the model's

- **The download took two and a half hours where an hour was due.** The rig's wired link had lost its carrier the day before and it was on Wi-Fi: one connection held about 20 MB/s and parallel ones made the total worse (two gave 8, four gave 5). The read token and the `hf` client changed nothing. With the cable back the same script ran at 60 to 140 MB/s. Check `ip -br link` before the host.
- **The rewrite, started beside a running tier arm, got that arm killed.** MiMo-V2.6-Flash was serving with a 96 GiB expert cache, 7 to 8 GiB free. I ran the rewrite in a systemd scope capped at 10 GiB, thinking the cap would protect the arm. It stalled in memory reclaim (5.5 GB written in four minutes), `systemd-oomd` read 53 % memory pressure in the user session against its limit of 50 %, and killed the largest cgroup under it: the editor's, which held the arm because the arm had been launched from the editor's terminal. The moment the server was gone the rewrite ran 25 times faster under the same cap. Not separated: whether the cap or huge-page compaction on a full machine made the stall. Since then: disk-heavy preparation runs on an idle rig, and a run is launched in a scope of its own (`systemd-run --user --scope`). The arm's side is in `llmvp/configs/archive/TIER_JUDGEMENTS.md`, 2026-12-18.

### The GPU steps (2026-12-18, the rig: 2x RTX 3090)

- **Turn checkpoints, built for this cache.** Family `deepseek41` drops earlier reasoning, so a session's seat is put back after every turn from a spare sequence. LLMVP refused the config at boot: the engine's spare takes a window of its seat, and this cache takes whole-sequence copies only. The operator: "Let's go ahead and build it out properly." Commit `8c15afe9`: the spare takes the whole seat and the restore takes the whole spare back.
  - The first gate run failed with that alone: a restored seat read 35 logits off. llama.cpp queues the buffers of a copy between two streams until its next decode, this cache zeroes a removed sequence at once, and the engine clears a checkpoint's source as soon as the copy returns. Tree commit `255641509` (above) and the shim's `seq_cp_applied` make every sequence copy complete before the call returns; the backend refuses spares on this cache without it.
  - `llmvp.py --session-history-gate --config deepseek-v4.1-flash-1214 --arms stream,state`: the seat's tokens equal the template's, a restored seat's 64 logits are bit-identical to a run without the checkpoint, and the put-back session stays within the cold seats' own difference. At a context of 16,384, and at 114,688 with `--set model.moe_stream_slots=16`: the gate's extra seats do not fit beside the serving slots.
- **The serving point is 29 slots at 114,688, not 1017's 31.** The spare is a third stream of this architecture's caches (seat, persona head, spare; 1017 held two), and at 31 slots card 0 ran out of memory, once at boot and once inside a turn. Effort 75, a 4,900-token prompt, generation over 1,024 tokens (512 on the first row), tok/s:

  | slots | exact (512) | exact | lean 0.5 | lean 1 | prompts read | card 0 keeps |
  |---|---|---|---|---|---|---|
  | 29 | 9.46 | 9.96 | 12.39 | 15.41 | 61 to 70 | 686 MiB |
  | 30 | 9.28 | 10.00 | 12.23 | 14.25 | 63 to 71 | 338 MiB |
  | 31 | out of memory | | | | | |

  1017 served keeping 690 MiB, so 29 keeps its margin. A sweep row's tokens are all reasoning at effort 75 and the sweep keeps no text: the rows say nothing about loops.
- **What a lean costs** (`../lean_quality.py`, 31 slots, one token a pass, pooled by `../lean_knee.py --prefix ds1214_`; records `../results/lean_quality_ds1214_*`), perplexity change against exact:

  | lean | code | prose | reasoning | pooled |
  |---|---|---|---|---|
  | 0.5 | -0.17 ± 0.75 | -0.36 ± 1.64 | +0.19 ± 0.36 | **+0.11 ± 0.32 %** |
  | 1.0 | -0.41 ± 1.09 | +0.34 ± 1.79 | -0.37 ± 0.58 | **-0.32 ± 0.49 %** |
  | 1.5 | +2.05 ± 1.40 | +2.79 ± 2.01 | +0.62 ± 0.65 | **+1.03 ± 0.57 %** |
  | 2.0 | +5.76 ± 1.85 | +6.30 ± 2.67 | +0.15 ± 1.06 | **+2.05 ± 0.87 %** |

  Lean 1 is the highest lean whose cost cannot be told from zero, so runs use `deepseek-v4.1-flash-1214-lean1`. 1017 at the same slots read +0.33 ± 0.38 % at 0.5 and +0.75 ± 0.54 % at 1. The speeds in those records are not to be used: I ran the LLMVP test suite twice while the code text was being timed. The speeds above are the sweep's.

### The stream gate reads DIFFERENT, and what is known about it

`llmvp.py --stream-gate --model <part 1> --packed <pack>`: the tree's `llama-completion` wrote ": a) epidote b) olivine c) pyroxene…" and ouro ": a) olivine b) epidote c) pyroxene…". By `llmvp/configs/reference.yaml` S3 the text must be identical, so this is a failed gate, and whether 1214 goes on is the operator's ruling. 1017's gate read identical on 2026-12-04; its weights are gone, so it cannot be read again. Record: `../results/ds1214_20261218/`.

- **The parting token is borderline for this model, though past the session arm's allowance.** With the tool's tokens forced through ouro, ouro's own top-two margin at the parting token is 0.65 logits at the gate's 16 slots (the allowance for a near tie is 0.5), and at 31 slots the tool's token sits 0.37 under ouro's top. An earlier token of the same answer has a margin of 0.07 and did not flip. For scale: the same tokens decoded in two cold seats of this model differ by up to 1.3 to 2.0 logits among the top twenty (the session-history gate's records), and a change of batch shape or slot count alone moved ouro's top logit after this prompt between 17.7 and 19.2.
- **These models' logits move by a small fixed amount under any change of arithmetic order or precision, at no cost in perplexity.** `llama-perplexity` against saved logits of the same text read one token a pass (mean KL divergence / same top token / perplexity ratio):

  | | DeepSeek-V4.1-Flash-1214, code | reasoning | MiMo-V2.6-Flash, code |
  |---|---|---|---|
  | the same run again | 0 / 100 % | 0 / 100 % | 0 / 100 % |
  | another slot count, one token a pass | 0 / 100 % | 0 / 100 % | 0 / 100 % |
  | the cards' sums in F32, not BF16 | 0.0051 / 98.7 % / 0.9995 ± 0.0045 | 0.0006 / 100 % | 0.0168 / 94.0 % / 1.011 ± 0.009 |
  | the text read as 512-token batches | 0.0057 / 97.6 % / 1.0010 ± 0.0043 | 0.0005 / 99.8 % | 0.0173 / 94.6 % / 1.003 ± 0.007 |
  | lean 0.5, for scale | 0.0198 / 95.0 % | 0.0024 / 99.6 % | |

  A batched read is bit-reproducible, does not depend on the loader's thread counts, and does depend on the slot count (16 against 31: 0.0050). MiMo-V2.6-Flash moves three times as far as DeepSeek and its gate reads IDENTICAL, so this movement is not what parts the two programs: where they run the same arithmetic the text is the same.
- **The two programs agree everywhere but on the gate's own prompt.** Eight other prompts of 3 to 33 tokens, each read as one batch at 31 slots (the six short ones again at 8 slots, where even a short batch needs waves): the same 24 tokens from both, several across a top-two margin under 0.3 logits. The gate's 30-token prompt cut to 5, 8, 11, 18, 25 and 28 tokens: the same. The whole prompt read as 16 + 14 or as 28 + 2 tokens: the same. Read as 29 + 1 (31 slots; ouro was fed the two parts as two decodes, the tool splits one) or as one batch of 30 (16, 24 and 31 slots, the cards' sums in BF16 or F32; F32 at 16 slots alone agrees, over 12 tokens): they part.
- **Ruled out:** the tool's warm-up (it skips one when streaming), the graph cache, the read-ahead settings, the BF16 staging of the cards' sums, the loader's timing, the context's fourteen settings (equal on both sides), the reserved graphs and compute buffers (equal), the wave plan (the loader's counts are equal: 40 remap calls, 920 waves, 2,575 loads), ouro's CPU thread count (4, 8 and 16 give the same logits), and stale memory on ouro's side: seven reads of the prompt in one process (a fresh context, a cleared one, a new context after the first was freed, a new one after another prompt) are bit-equal.
- **Not found:** why the tool's read of that one prompt differs. Not tried: ouro's logits against `llama-perplexity`'s saved logits over a whole chunk, and the tool under a memory checker.

### The scenario check and a session through the server

- **Scenarios** (`llmvp.py --parity --config deepseek-v4.1-flash-1214 --bundle moe-stream-ds41 --only --no-judge --max-tokens 1536`, exact, 29 slots): exit 0. Stateless answers, a three-turn session, the rollback scenario (four reasoned turns, each put back: 80, 151, 135 and 47 tokens of reasoning dropped, the seat growing by exactly the template's history form each turn), an abandoned turn, a rewind, and both recall probes found ("ZEBRA-417", "quartz-garnet-14"). The server's counters afterwards: 15 checkpoints taken, 14 restored, no restore failure, no scrub, no decode failure.
  - Effort 0 answered with no reasoning tokens. Efforts 50 and 100 wrote the same 167 tokens of reasoning: the effort line lives in the cached head, so every thinking turn on this config ran at `default_effort` (75), as the config then said (since the same evening a stateless request reads its level's head: "Thinking levels on this cache" below).
- **A session through the server, on the lean 1 variant** (`llmvp.py --session-history-gate --config deepseek-v4.1-flash-1214-lean1 --arms cost --effort 75 --url … --server-log logs/llmvp_server.log`: 24 scripted reasoning turns, three facts planted on the way and asked for by the last): PASSED. 22,801 tokens generated (2,130 of answer), 20,671 tokens of reasoning dropped from the history and 2,154 replayed, the seat 5,916 tokens deep at the end, all three facts recalled. 24 checkpoints taken, 24 restored, no failure. Generation 17.8 tok/s over the first five turns and 19.2 over the last five; card 0's memory did not move (23.4 GB used throughout).
  - A first run of 12 turns passed on its counters but never reached the question that asks for the facts, and its report read "recall: BRASS-41 False, EXP-7 False, 06:15 False"; without `--server-log` it also read "no spare-band boot line in the server's log". Both lines now say what happened: "recall: not asked (12 of 24 turns…)" and "the spares' boot line was not read".

### The operator's ruling, 2026-12-18

On the gate: "Largly agree. Did you check if the next token is simply boarderline enough to hit an inconsistant switch? After that, it should be fine with a note in the config." It was checked (the first point above) and the note is in the config's header. The model goes on with the gate's reading recorded, not passed.

The same day: a tier arm on the lean 1 variant ("Yes"), and "Remove the floor for this model until it proves it needs it": `temperature_floor` is gone from the config, which leaves the agent's per-step temperatures in force (creates at 0.28, design at 0.14, the critic at 0.07), the regime 1017 looped in. The arm is registered in `llmvp/configs/archive/TIER_JUDGEMENTS.md`.

### Thinking levels on this cache: a stateless request reads its level's head

The level is a line at the top of the system block ("Reasoning Effort: N …"), so it lives in the cached head. Other architectures pin one head per level on a band of sequences and fork the right one under a request, and move a session's body onto another head with a ranged copy between two sequences (the stale-body splice). This cache takes whole-sequence copies only (a ranged one is an assertion), and a pinned head would be one more stream of its caches each (380 MiB of cache, up to 700 MiB on card 0 all-in: two slots). So no level head is pinned here, and until the evening of 2026-12-18 every thinking turn ran at `default_effort` (75): the arm and both flights above were served that way.

With `model.reasoning_head_swap: true` (in the config since then; the operator: "implement the no body option that would be wanted anyway"):

- **A stateless request at another thinking level reads that level's head.** The seat is emptied, the head written at the asked level and the request's own tokens are read together from position 0, and the default head is forked back onto the seat afterwards. Nothing is approximated: the request runs on the prompt the template writes for its level. The cost is the read, on every such request: 1,897 tokens of head (1,963 with the test question), 20 s on the lean 1 variant and 23.5 s exact, where a request at the default level finds the head cached and reads 66 tokens. It costs no memory: the context still holds three streams, and card 0 holds 23,345 MiB at boot on the lean 1 variant, as without the key.
- **A request at 0 keeps the head it has** and answers with the gate closed, as before.
- **A session kept the head it started on** until 2026-12-19, the default level's, whatever its turns asked; the server counted those turns (`reasoningHeadKeptNoBand`). Since then a session runs each turn at the level it asks: "A session changes level", below.
- Set the key false and every thinking turn runs at `default_effort` again.

`formats/effort.head_carries_level` now counts a native range by its two ends, which is what lets the key load on this family (its one declared point is 0, with an empty line).

Checked on the rig (`../results/ds1214_20261218/levels/`):

- **Lean 1, one question asked nine times.** The requests at 100, 10, 50 and 100 each read 1,963 fresh tokens and report `effortPoint` as asked; those at the default, at 75 and at 0 read 66. Health afterwards: four heads read, none installed, `reasoningHeadKeptNoBand` 0 (no session ran).
- **Exact, the order default, default, 100, default.** The three default-level requests generated the same 1,130 tokens (1,020 of reasoning) and the same answer text, the third after the read at 100: the default head forked back serves as it did before. The comparison is the answer's text and both token counts; the reasoning text is not in the record. A first run of this control capped answers at 500 tokens, all four requests ended inside their reasoning with empty answers, and its "identical" lines compared empty strings: it is kept as `run_exact.out` and is not evidence. The second run's line about "two effort-100 answers" has one answer to compare and is not evidence either.
- **What the level did to the reasoning, on this one question.** Lean 1: 75 wrote 591, 569, 622 and 420 tokens of reasoning, 100 wrote 763 and 511, 10 wrote 523, 50 wrote 289. Exact: 75 wrote 1,020 and 100 wrote 699. That shows the level reaches the model (the text changes with it, and exact repeats at one level: the same counts and the same answer three times), not that a higher level reasons longer. Under a lean the same request asked twice gives different text, since which experts sit in slots depends on what ran before.
- The exact run's times are void: a test suite ran on the box beside it (23:42 to 23:45). Its claim is the identity of the answers.
- At effort 0 the model wrapped its answer in the persona file's choice form (`{"choice": "answer", "text": …}`) on a plain question. Seen once, not followed up.

Not built on 2026-12-18: a session at a level other than the default, and a ranged copy in the tree's dsv4 cache, which is what a mid-session change needs and which upstream does not have. Both were built the next day ("A session changes level", below).

### The default level is 100 since 2026-12-19

The operator, after the level check: "From what I could judge from bench numbers, this version of v4.1 has a lot of flexibility with reasoning length. The influence of the requested number seems to be more suggestive now which is a good trade for it not looping reasoning. Set the default to 100 and begin the top phase functional round." `default_effort` is 100 in the config: the cached head is written at 100, a request with no level or at 100 finds it cached, a stateless request at any other thinking level pays the head's read, and a session that asks no level runs at 100. Everything above this line was measured with the head at 75.

### A session changes level (2026-12-19)

The operator, on the night of 2026-12-18: "With that demonstration and time, I think it is worth the session investment for this architecture." A session on this cache now runs each turn at the thinking level the turn asks.

- **The first turn reads its level's head.** A seat with no body takes the head by reading its tokens (1,897; the default level's is forked from where it is pinned). Exact.
- **A later change is two copies on the seat's spare.** The seat's turn checkpoint is dropped (the spare is where it lives), the new head lands on the spare (read, or forked when it is the default's), the body's tail comes above it from the seat (`seq_cp(seat, spare, head_len, -1)`, tree commit `66c7a780f`), the result is checked against the seat's end, and it moves onto the cleared seat whole. The body's rows were computed under the old head and stay as they are: a STALE body, as in the hybrid splice (`dev/caching/HYBRID.md` §6). The heads of two levels have the same length (one token differs, the eighth), which the engine checks.
- **Where the tail copy cannot run now, the session replays.** The cache says so itself (`llama_memory_seq_cp_tail_ok`): a body shorter than the raw window (128 tokens), a rollback pending, a stream copy queued. The head then goes onto the cleared seat whole and the session re-reads its history under it: exact, at the price of the read.
- **On a bundle without the tail copy** (shim below 0.5.0: no capability `seq_cp_tail`) a session's first turn still reads its level's head, and its later turns keep that head whatever they ask; the server counts those turns (`reasoningHeadKeptNoBand`) and logs them at INFO.
- **A turn at 0 keeps the head it has** and closes the gate, as before.
- Health counts each: `reasoningHeadReads`, `reasoningHeadSplices`, `reasoningHeadReplays`, `reasoningHeadKeptNotThinking`, and `reasoningHeadKeptNoBand` on a bundle without the tail copy.

Checked on the rig, on a test bundle built from the tree with the tail copy (`moe-stream-ds41-tail_test`; the records and the drivers are in `../results/ds1214_20261219/session_levels/`):

- **The tail copy equals a whole copy** (`stale_body_probe.py --chunk 1`, the exact config, a 115-token head at 100 and at 10, a 613-token body, 32 steps along the answer under the head at 10). The two-copy assembly with the SAME head on both sides (`check_AA`: nothing stale in it) sits 0.546867 logits from the untouched seat, and so do, to every digit: the seat copied whole to another sequence (`whole_copy`), that copy moved back (`copy_back`), and the untouched seat after a whole copy between two OTHER sequences (`dummy_copy`). The untouched seat beside a second sequence that only decodes (`bystander`) repeats to 0. So the 0.55 belongs to the context after any copy between streams and not to the rows the copy moved: `llama_context::memory_update` drops the graph's results and reserves a worst-case graph again when a copy is applied. A copy's effect is therefore measured against a control that made a copy too.
- **What the stale body costs, on that one case.** Leaving the old head in place sits 9.14 logits (max; 4.95 at the first step, median 1.80) from the exact seat under the new head; the splice sits 3.61 (2.44 at the first step, median 1.24), one argmax of 32 off in both. The exact seat decoded in other pass sizes sits 4.33 from itself (median 0.77, no argmax off): on this model at 29 slots a pass of several tokens does not repeat bit for bit, which is why the probe decodes one token a pass (`--chunk 1`).
- **The session-history gate's state arm reads the same on this code and on main's** (`state_*.json`): with the head at 37 the session read its head at 37 at the first turn, the turn at 0 kept it, four checkpoints taken and three restored, none failed. Its (a) and (b) lines are the ones the config's header records (accepted with a note by the operator).
- **A served session, lean 1** (`session_levels_1.json`). Seven turns asking 10, 10, 100, 50, the default, 0, 50: each answered at the level asked (`effortPoint`), the turn at 0 without reasoning on the head at 100, and the seventh recalled the code word given in the first. Head work: one read at the first turn, a splice at each change (with a read where the level was not the default's), nothing on the turn that repeats a level. A second session with a 41-token body asked 30 and then the default: both changes replayed, as the cache's answer says they must.
- Times in that record are one run on a box doing nothing else, as the turn's wall time less its own prefill and decode: the three turns that read a head (50 twice, 30 once) carry 26 s each; the three changes onto the pinned default head (two splices, one replay) carry 0.5 to 0.7 s.

Not measured: the stale body over a long session with many changes (the hybrid measurement of `dev/caching/HYBRID.md` §6 is on another architecture), and whether the level steers a spliced session's reasoning as it does a fresh one's beyond the one turn above.
