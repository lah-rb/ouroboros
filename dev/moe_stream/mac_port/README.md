# MoE streaming on the Mac (Metal): MiMo-V2.6-Pro, and a comparison with the box (2026-12-09)

The operator (2026-12-09): "Can you start copying Mimo V2.6 pros weight over to the mac to test streaming over
there?", then "Go ahead with the Metal streaming bundle and Mac config then run lean tests as a smoke and comparison
point agaist the record on this box."

The Mac is an M1 Ultra with 128 GB of unified memory, its internal SSD, and a GPU memory limit of 113 GiB
(`iogpu.wired_limit_mb=116000`). The box's record is `../MIMO_1T_STREAMING.md` (two 3090s, a three-drive stripe).

## What was built

- **Weights.** The seven GGUF shards (554 GB) at `~/models/moe_stream/mimo-v2.6-pro-rl/` on the Mac, copied from
  the box's stripe and hashed on both sides (7 of 7 sha256 agree; `SHA256SUMS` beside them). The packed expert set
  was not copied: its decode is CUDA code.
- **Tree.** `~/build/moe_stream_ds41/llama.cpp` on the Mac, branch `ds41-stream`: upstream `e5cd6e34b` plus
  `../ds41_port/stream_e5cd6e34b.patch`. Its diff against upstream hashes the same as the box's tree.
- **The port is one line.** The first Metal build stopped at `O_DIRECT`, which macOS does not have, in the open of
  the packed experts' file (our code; the upstream PR's own reads already fall back to buffered there). The flag is
  now a constant that is 0 where `O_DIRECT` is missing (`bbe556fae` in the box's tree, `af2305391` in the
  Mac's, the same change). Nothing else needed touching: the CUDA entry points are looked up at run time and are simply absent.
- **Bundle.** `~/llmvp_backends/moe-stream-ds41` on the Mac (`build_bundle.py --name moe-stream-ds41 --tree ...`,
  run from the Mac's checkout: the shim's build directory remembers which source path configured it;
  Metal with bf16 and the embedded library, Apple clang 21.0.0), the box's bundle name for the box's tree. The
  tree's `llama-completion` and `llama-perplexity` were built beside it for the gates and the runs below.
- **Configs.** `configs/mimo-v2.6-pro/mimo-v2.6-pro-mac.yaml` and its `-lean05` / `-lean1` variants.
- **`llmvp.py --stream-gate`** takes the Mac's tree, bundle and environment on macOS.

## The exactness gate on Metal

Streamed logits against resident logits on the same text (`llama-perplexity --kl-divergence`, 3 chunks of 512
tokens). Exact means KL divergence 0 and 100 % same top token. Scripts: `gate_metal.sh`, `gate_olmoe.sh`.

**gpt-oss-20b MXFP4** (32 experts, 4 used). Its builder has no lookahead hook, so this gates the base path:

| test | result |
|---|---|
| prompt batches (`-ub 512`), 16 slots | exact |
| one token a pass (`-ub 1`), 8 slots | exact |
| the same with `--moe-stream-direct` | exact; the loader says "O_DIRECT not usable, falling back to buffered" |

**OLMoE Q4_K_M** (64 experts, 8 used; its builder carries the lookahead hint, as MiMo's does):

| test | result |
|---|---|
| `-ub 1`, 16 slots | exact |
| the same with read-ahead, upload-ahead and their pool | exact |
| routing lean 0.5 (lookahead 0.25) | KLD 0.034, same top token 92.9 % (the lean takes effect) |
| routing lean 1 (lookahead 1) | KLD 0.098, 88.1 % |
| prompt batches (`-ub 512`), 32 slots | exact |

MiMo itself cannot be held resident here, so it has no resident reference on this machine. Its answer to the
reference prompt is the calcite identification with the correct band assignments, at every lean.

## What the Mac's stall is made of

`mimo_run.sh` is the box's `measure_mimo.py` line without the two-card split: the mineralogist prompt (89 tokens),
greedy, 8,192 context, one token a pass.

- **A copy into a slot is nearly free: 0.6–0.9 ms a load.** The slots are wired GPU memory in the same RAM, so
  there is no link to cross. On the box the two PCIe links are most of the stall.
- **The SSD is the wall.** At 17 slots a token loads ~348 experts (the box's count at 17 slots), 7 GB, and the
  runs read at 5–7 GB/s whatever the reader settings: 1.0 tok/s. The box serves two thirds of its loads from a
  96 GiB pinned RAM cache and reads the rest at 16–20 GB/s.
- **The compute is ~136 ms a token** (lean 2: 189 ms a token of which 53 ms is stall). The box's is ~31 ms. So
  ~7 tok/s is this machine's ceiling however the experts arrive.

## Tuning (exact, 128 tokens)

| slots | reads | RAM cache | read-ahead + upload-ahead | tok/s | hit rate | wired |
|---|---|---|---|---|---|---|
| 17 | one pread a weight | – | – | 0.97 | 36 % | 46.8 GiB |
| 17 | 1 MiB × 16 readers, overlap | – | – | 0.99 | 37 % | 46.7 |
| 48 | one pread a weight | – | – | 1.06 | 55 % | 86.5 |
| 48 | 1 MiB × 16, overlap | – | – | 1.13 | 55 % | 86.4 |
| 56 | 1 MiB × 16, overlap | – | – | 1.18 | 58 % | 96.4 |
| 56 | 1 MiB × 16, overlap | 8 GiB | yes | 1.25 | 58 % | 96.5 |
| 56 | 1 MiB × 16, overlap | 4 GiB | yes | 1.36 | 58 % | 96.5 |
| 60 | 1 MiB × 16, overlap | 4 GiB | yes | **1.38** | 59 % | 101.7 |
| 64 | 1 MiB × 16, overlap | 2 GiB | yes | 1.40 | 61 % | 106.8 |
| 60 | 512 KiB × 32, overlap | 4 GiB | yes | 1.36 | 59 % | 101.7 |
| 40 | 1 MiB × 16, overlap | 32 GiB | yes | **0.55** | 51 % | 80.5 |

- **More slots help slowly.** From 17 to 56 slots the hit rate goes from 37 % to 58 %: a layer's experts have a
  long tail.
- **The loader's RAM cache must stay small here.** It is ordinary pageable memory on this build (the box pins it
  through CUDA). Beside 76 GiB of wired slots, a 32 GiB cache went into the compressor (28 GiB) and swap (12 GB)
  and the run fell to 0.55 tok/s. Even 8 GiB against 4 GiB costs 8 %. It is kept as the read-ahead's pool.
- **Read-ahead works on Metal:** 77 % of the guesses read are used, 83–88 % of the loads issued ahead are asked
  for. Worth ~+15 % with the small pool.
- Two arms at 24 slots with a 56 GiB RAM cache were stopped when the 32 GiB arm showed why they would fail.
- **60 slots** is the setting: 64 is 1.5 % faster and leaves 6.5 GiB under the GPU limit before a larger context.

## The comparison (256 greedy tokens, 8,192 context, one token a pass)

`compare.sh`. The Mac at 60 slots with a 4 GiB pool, read-ahead and upload-ahead; the box's record at 17 slots with
packed experts, a 96 GiB pinned RAM cache and the stripe (`../MIMO_1T_STREAMING.md`, steps 31–34).

| | Mac tok/s | hit rate | loads | box tok/s | Mac / box |
|---|---|---|---|---|---|
| exact | **1.42** | 61.5 % | 75,515 | 3.45 | 0.41 |
| lean 0.5 (lookahead 0.25) | **2.75** | 84.1 % | 32,445 | 6.03 | 0.46 |
| lean 1 (lookahead 1) | **4.11** | 91.4 % | 16,808 | 8.22 | 0.50 |
| lean 2 (lookahead 2) | **5.29** | 95.9 % | 8,056 | 12.78 | 0.41 |

- The Mac runs MiMo at 41–50 % of the box's rate at every setting.
- The lean buys more here in ratio (exact → lean 1 is 2.9× on the Mac, 2.4× on the box): with 60 slots a lean has
  more loaded experts to choose among, and the hit rate reaches 91 % at lean 1.
- Under lean 2 the Mac is within 30 % of its own compute ceiling; the box's ceiling is 31.9 tok/s.

## Prompt reading

The box reads prompts through its skip-waves path, which is CUDA code. On Metal the upstream PR's own waves do it,
and they are exact (the gates above). The cold 89-token reference prompt: 1.96 tok/s in one 512-token batch,
1.43 at seven tokens a pass, 1.27 one token a pass. A batch that uses most of a layer's 384 experts has to read
most of the 531 GB, so a full 512-token batch is ~80 s at the SSD's rate (my arithmetic, not measured).

## What the leans cost on the Mac

`prompt_and_quality.sh`: teacher-forced against the Mac's own exact logits (`llama-perplexity --kl-divergence`,
`text_code.txt`, 2 chunks of 512 tokens, one token a pass, 60 slots, the comparison's environment).

| | perplexity vs exact | mean KLD | same top token |
|---|---|---|---|
| exact, run again (control) | 1.000000 | 0 (−0.000001) | 100 % |
| lean 0.5 (lookahead 0.25) | −0.4 ± 1.1 % | 0.032 | 93.5 % |
| lean 1 (lookahead 1) | +1.8 ± 1.7 % | 0.050 | 92.4 % |
| lean 2 (lookahead 2) | +8.1 ± 2.7 % | 0.119 | 88.6 % |

- **The exact path repeats bit for bit on Metal** with read-ahead and upload-ahead on.
- **The costs are the box's:** there lean 0.5 is level with harmless reordering, lean 1 costs ~1.5–2 % and lean 2
  7–9 % (steps 27–35, 17 slots, several texts pooled). This is one text and 1,024 tokens; the box's lesson holds
  that a single leaned run moves a point or two.
- The exact baseline's perplexity on this text is 3.37.

## Through LLMVP

- **`llmvp.py --stream-gate --slots 60 --n 48 --ub 512` on the Mac: IDENTICAL.** ouro_llama over the Metal bundle
  writes the same 48 tokens as the tree's `llama-completion` ("... The correct answer is A. calcite. ...").
- **The server boots on `mimo-v2.6-pro-mac`** (from a copy of this tree on the Mac, its checkout untouched):
  "llama.cpp binding: ouro_llama, bundle moe-stream-ds41 (...; by default)", 60 cache slots at 32,768 context.
  The 1,867-token persona head is read in 288 s (6.5 tok/s, in 512-token batches). A completion through GraphQL
  with thinking off answered the calcite question correctly: first token after 36.6 s (the question's tokens),
  160 tokens in 157 s.

## Left open

- No Ouroboros arm has run on the Mac's config; these are a smoke and a comparison point.
- The slots could be read into directly (no copy at all) and the reads could bypass the page cache
  (`F_NOCACHE`); neither is built. The copy is 0.85 ms of a 5.9 ms load, and the reads are already at the SSD's
  rate, so neither can be large.
- A pinned (wired) RAM cache was not tried. It would compete with slots for the same memory.
