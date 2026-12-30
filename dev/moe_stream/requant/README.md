# A streamed model's always-on part at fewer bits, with an importance matrix

The procedure is step S12 of `llmvp/configs/reference.yaml`; this file has the commands in order, what MiMo-V2.6-Pro measured (2026-12-23) and what Kimi K3.1 Pro did (2026-12-28). Python is `llmvp/.venv/bin/python`. The steps marked *cards* need both, with LLMVP stopped and the RAM cache's size plus 8 GiB truly free.

| | command | |
|---|---|---|
| 1 | `texts.py --config C --calibration FILE ... --score FILE:CHUNKS ... --out DIR` | `calibration.txt`, `calibration.json` (its tokens), `score.json`; refuses shared text |
| 2 | `bench.py --config C --dir DIR [--save-every N] imatrix` | *cards*; `matrix.gguf`, `matrix.gguf.experts.tsv`; with `--save-every` a copy every N chunks, `matrix.part.gguf.at_K` |
| 2a | `matrix.py trend DIR` | from the copies: what each step of text still moved, the text added as a matrix of its own, two halves that share no text; seconds, while the pass runs too |
| 2b | `matrix.py halves DIR A.gguf B.gguf`, step 4 with each and with none, then `matrix.py regret --source WORK/dense.gguf --none WORK/dense-NONE.gguf --a WORK/dense-A.gguf --b WORK/dense-B.gguf --ma A.gguf --mb B.gguf [--layers ...]` | what the noise left in the matrix costs in what the quantiser writes: SETTLED, or EXTEND THE PASS and exit 1 |
| 3 | `matrix.py clean DIR/matrix.gguf DIR/clean.gguf` | leaves out tensors whose input was all zero |
| 4a | `type_rules.py --trunk TRUNK_PART1 --types FILE ... --bin TREE/build/bin` | a type file against the headers: every tensor by one rule, the size by role, `llama-quantize --dry-run` the same; seconds |
| 4 | `make_trunk.py [--source GGUF_DIR] --pack PACK --work WORK --name NAME --types types/attn_q5_k.txt --base TYPE --imatrix DIR/clean.gguf --bin TREE/build/bin` | one a candidate; CPU |
| 5 | `bench.py --config C --dir DIR --trunks WORK answers ref control score:NAME ...` | *cards*; `DIR/scores/*.npz` |
| 5a | `bench.py --config C --dir DIR --written ref control lean:0.5 lean:1 lean:2` | *cards*; what a routing lean costs on the config that is served: every sequence read as a turn is written, a prompt and then a token a pass |
| 6 | `table.py DIR/scores [--size ARM=PATH] [--pair ARM:OTHER]` | each arm against the control; the directory is the one that holds the `.npz` |
| 7 | `../split/variant.py (--source GGUF_DIR \| --pack PACK) --trunk WORK/NAME --out NEW_DIR` | the chosen one as a model of its own; the original's pack serves it |

`types/kimi_*.txt` name each always-on tensor of Kimi K3.1 Pro once, what stays as published included, so `make_trunk.py` holds `llama-quantize` to them (62.43 GB to 38.39 with attention and KDA at IQ4_XS, to 44.05 at Q5_K, to 33.51 with the shared experts and the routed projections at IQ4_XS too; `kimi_alloc-*` raise one group of the first, `kimi_mix-*` combine them: all scored below). The first files, MiMo's, end in `.*=`: the first match wins.
`matrix.py compare A B` holds two passes over the same tokens together: the check of a matrix, since the pass's own perplexity says nothing.
`matrix.py trend`, `halves` and `regret` say whether more text would still move it (the tool's head has the measure and the rule). A copy named `at_N` holds N - 1 chunks, and N of the one tensor a pass collects first: the tools go by each tensor's own count. For `regret`, `make_trunk.py` leaves what the quantiser wrote as `WORK/dense-NAME.gguf`; the two halves' trunks can go once it has spoken (`llmvp.py --single-copy forget`).
C is the model's exact config, and every card step runs in its shape (`onboarding/_gate.py`, `config_run`): layers on the CPU, a store of experts in memory and a prompt pool included (Kimi K3.1 Pro). There the matrix takes one chunk as long as the micro-batch a pass, the config's own or `--batch N`: several chunks a pass are several streams of cells, and the tree aborts on host slots beside those (`src/llama-context.cpp`, `graph_build_member`). `--most N` shortens the answers, which are written a token a pass. A step's time limit comes from its size (`Bench.minutes`).
The tree needs branch `imatrix-streamed` (in `split` from `bade45310`): before it, `llama-imatrix` under tensor split computed something else without a word.
The packer's rule holds for `make_trunk.py` too: a feed-forward width that is no multiple of 256 (gpt-oss-20b's 2,880) is refused.

## What MiMo-V2.6-Pro measured

26 chunks of 512 tokens against Q8_0 read in the same shape. "Above the control" is paired chunk by chunk, ± one standard error. The control is the original read at another micro-batch and slot count: perplexity +0.31 ± 0.24 %, KLD 0.0140. Every arm was requantised from Q8_0.

| attention | rest | matrix | GB | perplexity above the control, % | KLD above the control |
|---|---|---|---|---|---|
| Q6_K | Q8_0 | | 18.3 | -0.33 ± 0.35 | +0.0048 ± 0.0012 |
| Q6_K | Q8_0 | yes | 18.3 | -0.12 ± 0.23 | +0.0023 ± 0.0007 |
| Q5_K | Q6_K | | 15.3 | -0.25 ± 0.23 | +0.0102 ± 0.0017 |
| Q5_K | Q6_K | yes | 15.3 | -0.23 ± 0.35 | +0.0053 ± 0.0009 |
| Q4_K | Q6_K | | 13.0 | +0.21 ± 0.28 | +0.0222 ± 0.0033 |
| Q4_K | Q6_K | yes | 13.0 | -0.09 ± 0.32 | +0.0135 ± 0.0020 |
| IQ4_XS | Q6_K | | 12.4 | +0.29 ± 0.33 | +0.0223 ± 0.0032 |
| IQ4_XS | Q6_K | yes | 12.4 | -0.17 ± 0.41 | +0.0133 ± 0.0019 |
| Q4_K | Q4_K, embeddings and head too | | 12.4 | **+1.38 ± 0.26** | +0.0304 ± 0.0044 |
| Q4_K | Q4_K, embeddings and head too | yes | 12.4 | **+0.67 ± 0.30** | +0.0190 ± 0.0028 |
| IQ3_S | Q6_K | | 10.7 | **+3.95 ± 0.83** | +0.0787 ± 0.0116 |
| IQ3_S | Q6_K | yes | 10.7 | **+1.12 ± 0.39** | +0.0330 ± 0.0045 |

- **The matrix takes 38 to 40 % off the excess KLD at 4 bits,** 48 % at Q5_K, 58 % at 3.4. It is made from 49,152 tokens here; 25k, 99k and 49k of a public text read within the noise of it.
- **Embeddings and head at Q4_K cost 1.00 ± 0.39 % of perplexity** by themselves.
- **End tokens:** all 22 places where the original ended its thinking or its turn were kept by every arm.
- **ik_llama.cpp's types,** by emulation in Q8_0: IQ4_K is worth 0.3 bit, the trellis types 0.2, IQ5_K, IQ6_K and IQ4_KS nothing that 26 chunks can tell. Less than one slot on MiMo: no port.

LLMVP's slot sweep at 114,688, 512 generated tokens, one run each (tok/s):

| always-on part | slots | exact | lean 0.5 |
|---|---|---|---|
| Q8_0, 22.9 GB | 12 | 2.49 | 3.94 |
| Q5_K + matrix, 15.3 GB | 17 (18 ran out) | 2.69 | 4.50 |
| IQ4_XS + matrix, 12.4 GB | 19 (20 ran out) | 2.74 | 4.67 |

## What Kimi K3.1 Pro measured

2026-12-28 and 29. Its always-on part is 62.4 GB as published (Q8_0), more than two 24 GB cards hold beside a context: the matrix was made with 28 of its 94 layers on the CPU, the candidates scored with every layer on the cards.

**The pass.** 24,576 tokens in 12 chunks of 2,048: ten whole turns of an agent's run in Kimi's own message format, each followed by as many tokens of three other kinds of text (an agent's work, public prose, public code), so that every prefix is about half turns. 3 h 41 min, 17.5 to 20 minutes a chunk, a copy every second chunk. Perplexity 7.05 ± 0.19; `experts.tsv` 92 rows of 896, each summing to 16 × 24,576.

- **With layers on the CPU the pass is the CPU's, and 2,048 is the block.** ONE thread evaluates those layers' experts for a prompt, about 15 ms a token a CPU layer (31 s a layer at 2,048 rows), and a larger block takes layers off the cards: the compute buffer a card is 954 / 1,912 / 3,840 / 7,744 MiB at 1,024 / 2,048 / 4,096 / 8,192 rows, with a window as long as the block. By that arithmetic a token costs 0.54 / 0.46 / 0.45 / 0.52 / 0.73 s at 512 / 1,024 / 2,048 / 4,096 / 8,192 rows; 0.51 was measured at 2,048, and at 8,192 (45 layers on the cards) the first chunk was not done after an hour. Quantiser runs on the same CPU slowed the pass by 13 %.
- **Settled, by the rule written down before the result.** Each 4,096 tokens more moved a typical tensor by 6.3, 3.2, 2.2, 1.9 and 1.5 %, the last 2,048 by 0.7 %. The text added at a step, as a matrix of its own, differed from the copy before by 9.5, 7.9, 7.6, 8.4, 8.1 and 9.0 %: flat, so noise and no other kind of text. Halves of 12,288 tokens differ by 4.2 % in the median and 11.5 % at the 90th percentile (`attn_output` 14.2 %, `ffn_down_shexp` 12.6 %, `attn_v_b` 10.9 %, the rest 3 to 5 %; at worst 96 %, `blk.88.ffn_down_shexp`). `regret` on those halves, with the attention-IQ4_XS type file over 190 tensors of 16 layers: GAIN 14.9 % in the median (attention and KDA 7.4 %, the shared experts 61.6 %, the latent projections 19.9 %), REGRET 0.033 % in the median and 0.46 % at the 90th percentile against a limit of 3.0 %, 72 % of the weights written identically. The worst tensor, `blk.22.ffn_down_shexp`, reads a regret of 28.6 % beside a gain of 513 %. At 10,240 tokens of text, halves of 6,144 and 4,096, the check had passed already (0.09 % and 1.14 %). The halves were quantised by `llama-quantize` directly, with `make_trunk.py`'s line.
- **The matrix is worth most on the shared experts,** and takes 30 % (16 to 41) off the excess KLD of the first plan on set 1, 20 % on set 2.

**The scores,** against the Q8_0 part, KLD above the control (the Q8_0 part read at a micro-batch of 512: 0.0099 and 0.0092 of its own). Set 1 is 12 chunks of 512 held out of the pass's three kinds of text; set 2 is 8 chunks Kimi cannot have seen (this repository's code; an agent run's reasoning and answers, without their prompts), with the Q8_0 part's own 12 answers for the end tokens. Every candidate is attention and KDA at IQ4_XS, embeddings, head and the rest at Q6_K, with what the row says changed; all with the matrix but one.

| type file | what differs | GB | set 1 | set 2 | perplexity above the control, % | closes kept, of 19 |
|---|---|---|---|---|---|---|
| `kimi_alloc-mla-q6k` | the 24 MLA layers' attention Q6_K | 40.0 | +0.0123 ± 0.0034 | +0.0132 ± 0.0026 | +0.93 ± 0.65, +1.22 ± 0.53 | 18 |
| `kimi_mix-a8` | MLA Q8_0, shared experts and latent projections Q5_K | 39.0 | +0.0157 ± 0.0043 | +0.0157 ± 0.0027 | +1.16 ± 0.66, +1.86 ± 0.67 | 19 |
| **`kimi_mix-d`, served** | MLA Q5_K, shared Q5_K, KDA mixers IQ3_S | 36.4 | +0.0176 ± 0.0037 | +0.0170 ± 0.0015 | +1.93 ± 0.81, +1.37 ± 0.71 | 19 |
| `kimi_mix-a` | MLA Q6_K, shared Q5_K | 37.7 | +0.0175 ± 0.0053 | +0.0175 ± 0.0025 | +1.59 ± 0.88, +1.76 ± 0.62 | 18 |
| `kimi_mix-b` | MLA Q5_K, shared Q5_K | 37.0 | +0.0182 ± 0.0048 | +0.0181 ± 0.0029 | +1.45 ± 0.66, +2.27 ± 0.67 | 18 |
| `kimi_mix-c` | mix-a, KDA mixers and the KDA attention of layers 0 to 46 IQ3_S | 35.8 | +0.0214 ± 0.0061 | +0.0182 ± 0.0015 | +1.76 ± 0.68, +1.15 ± 1.00 | 19 |
| `kimi_attn_iq4_xs` | nothing: the first plan | 38.4 | +0.0237 ± 0.0072 | +0.0194 ± 0.0026 | +1.82 ± 0.91, +1.68 ± 0.52 | 18 |
| `kimi_shared_q5_k` | shared Q5_K | 36.2 | +0.0266 ± 0.0078 | +0.0215 ± 0.0023 | +2.32 ± 1.20, +1.95 ± 0.94 | 18 |
| `kimi_attn_iq4_xs` | no matrix | 38.4 | +0.0340 ± 0.0098 | +0.0243 ± 0.0021 | +3.60 ± 1.13, +2.14 ± 0.61 | 18 |
| `kimi_shared_iq4_xs` | shared IQ4_XS | 33.5 | +0.0436 ± 0.0123 | +0.0305 ± 0.0013 | +3.66 ± 1.01, +1.79 ± 0.64 | 17 |

One group of the first plan raised at a time (set 1, against `kimi_attn_iq4_xs`):

| group raised | GB added | KLD | share of the excess |
|---|---|---|---|
| the 24 MLA layers' attention to Q6_K | +1.57 | -0.0115 ± 0.0045 | -48 % (-62 to -31) |
| the first and the last four layers to Q6_K | +0.84 | -0.0061 ± 0.0029 | -26 % (-34 to -12) |
| KDA attention of layers 47 to 92 to Q5_K | +1.82 | -0.0050 ± 0.0018 | -21 % (-24 to -16) |
| the low-rank projections to Q8_0 | +0.77 | -0.0048 ± 0.0027 | -20 % (-35 to -2) |
| KDA attention of layers 0 to 46 to Q5_K | +1.98 | -0.0014 ± 0.0014 | -6 % |
| the KDA mixers (`ssm_f_a`, `ssm_g`, `ssm_beta`) to Q6_K | +1.79 | -0.0003 ± 0.0016 | -1 % |

- **Half of the 4-bit cost is in the 24 MLA attention layers,** 9 % of the part. The first plan cost Kimi twice what it cost MiMo (+0.024 against +0.013); with those layers at Q6_K it costs the same. The groups overlap (layers 3, 91 and 92 are MLA layers, and most low-rank projections are theirs).
- **Find where the excess lies before porting a quantiser.** ik_llama.cpp's IQ4_K was worth 0.3 bit on MiMo, about an eighth of this excess; one group raised took half.
- **MLA at Q8_0 against Q6_K buys -0.0019 ± 0.0013 for 1.3 GB,** the dearest step measured. The shared experts are not free at Q5_K once the MLA layers are raised (+0.0053 ± 0.0025 against Q6_K, 2.2 GB) and cost +0.011 to +0.020 at IQ4_XS. The KDA mixers at IQ3_S cost nothing that shows (mix-d against mix-b -0.0006 ± 0.0021); with the lower KDA attention there too, +0.0038 ± 0.0012.
- **The shape a candidate is read in costs nothing:** the first plan with 28 layers on the CPU, as the Q8_0 part must be read, against every layer on the cards: +0.0004 ± 0.0018. So a candidate is scored in 6 minutes, where the reference and the control took 57 and 64.
- **A public text can be one the model knows.** Kimi reads public llama.cpp source at a perplexity of 1.16 (public prose 2.38, an agent's work 8.65): that third of set 1 tells candidates apart poorly, and set 2 was made for it. The two sets rank the candidates alike.
- **End tokens:** every end of turn is kept by every candidate. The close most of them miss is one the Q8_0 part itself gave 0.264 (the candidates 0.20 to 0.29); all-IQ4_XS also drops one it held at 0.58.
- A candidate is built in 4 to 7 minutes on the CPU from `WORK/dense.gguf`. **Only the served one is kept** (the operator, 2026-12-29): the other fourteen trunks are deleted, 535 GB, and each is `make_trunk.py` again with its type file, the Q8_0 trunk and the matrix, which lies with the pass's copies, the experts' counts and the calibration text in `/mnt/rockolmo/models/moe_stream/kimi-k3.1-pro-imatrix/`.
- **`WORK/dense.gguf` is deleted too** (62.4 GB, `/mnt/rockolmo2/kimi_requant/dense.gguf`; the operator, 2026-12-29: "dense.gguf can go if it is documented"). It was the Q8_0 trunk's always-on tensors as one plain GGUF, which `llama-quantize` wants in place of a trunk. `make_trunk.py` writes it again as its step 2 whenever `WORK/dense.gguf` is missing: `make_trunk.py --pack /mnt/stream/kimi-k3.1-pro-pack3 --work WORK --name NAME --types types/kimi_NAME.txt --base Q6_K --imatrix /mnt/rockolmo/models/moe_stream/kimi-k3.1-pro-imatrix/clean.gguf --bin TREE/build/bin` reads the Q8_0 trunk the pack was made with, and needs 62 GB free in `WORK` beside the candidate's own size twice.

Which part is served follows from the prompt block it leaves room for, at the full window of 114,688 (LLMVP's slot sweep on `kimi_mix-c`, split 52:48, both cards' links for prompts, no card slot, no member; a 4,096-token prompt, 256 generated, one run each, tok/s):

| block, window | prompt, exact | prompt, lean 0.5 | generation, exact and lean 0.5 | the largest part beside it, by `onboarding.card_fit` |
|---|---|---|---|---|
| 512, 114,688 | 10.0 | 13.1 | 0.96, 1.62 | 40.0 GB, and a card slot |
| 1,024, 114,688 | 17.4 | 22.0 | 0.96, 1.57 | 40.0 GB, just |
| 2,048, 114,688 | 30.7 | 36.7 | 0.96, 1.57 | 36.4 GB (37.0 leaves a card 400 MiB) |
| 4,096, 32,768 | 52.7 | 57.3 | 0.96, 1.58 | 36.4 GB, at that window only |

The parts that fit only the smaller blocks are better by 0.004 to 0.005 KLD, inside the error, for a third or a half of the prompt speed: `kimi_mix-d` at 2,048 is served (the operator, 2026-12-29; `llmvp/configs/kimi-k3.1-pro/kimi-k3.1-pro-mix-d.yaml`). With one link the prompts read 18.5 and 33.2 tok/s at 2,048 and 4,096. Generation does not move with the block. A prompt of 64 tokens took 20 s: a short prompt pays most of a sweep.

**What a routing lean costs on the served part** (2026-12-29; `kimi_mix-d` exact against itself leaned, the rig alone, block 2,048, window 114,688; set 2's 8 chunks and 12 answers read as a turn is written, `bench.py --written`; above the control, the plain micro-batch read: +0.25 ± 0.49 % perplexity, KLD 0.0111, 95.0 % same first choice). Speeds are one run of 256 tokens after a 4,096-token prompt.

| lean | generation, tok/s | perplexity above the control, % | KLD above the control | same first choice, % | closes kept of 19, ends of 6 |
|---|---|---|---|---|---|
| exact | 0.95 | | | | 19, 6 |
| **0.5, the floor for runs** | 1.55 | +0.57 ± 0.78 | +0.0398 ± 0.0024 | 89.2 | 18, 6 |
| 1 | 1.92 | +3.40 ± 1.31 | +0.0844 ± 0.0085 | 85.9 | 18, 6 |
| 2 | 2.21 | +16.24 ± 2.16 | +0.2341 ± 0.0219 | 76.4 | 19, 6 |

- **A lean costs Kimi about twice what it costs MiMo** (MiMo-V2.6-Pro: +0.3, +1.6 and +8.2 % perplexity at 0.5, 1 and 2). Lean 1 doubles the excess of 0.5 (KLD +0.0447 ± 0.0070 more), lean 2 nearly triples that of 1 (+0.1496 ± 0.0144).
- **0.5 is the floor for Kimi's runs** (the operator, 2026-12-29: "Go with 0.5 for the lean"; `kimi-k3.1-pro-mix-d-lean05.yaml`): inside the perplexity's error, and a KLD 2.3 times the requantisation's own +0.017.
- **A lean is priced as a turn is written:** a sequence's first half (an answer's prompt) in micro-batches and the rest a token a pass, since a lean favours the experts the tokens before left at hand. That is the model's own generation speed (4,600 passes, 80 minutes exact), and both the reference and each lean are read so; the plain read in micro-batches is the control.
- **Kimi's routing is as concentrated as MiMo's by share of experts, and 2.7 times thinner by the gigabyte** (use counts of the calibration passes, the median layer). The top 5, 10 and 25 % of a layer's experts hold 22, 34 and 56 % of its uses (MiMo on its own turns 25, 38, 63 %). But the experts are 1,446 GB against 531: a token touches 25.8 GB of them against 11.1, 96 GB hold 26 % of the uses against 52 %, and half the uses need 297 GB against 86 to 90. So a lean buys a little less a step (1.63, 2.02 and 2.33 times the exact speed at 0.5, 1 and 2; MiMo about 1.7 and 2.3 at 0.5 and 1), and a member with 96 GB holds a quarter of the uses where MiMo's holds half.

## Not known

- **On the cards these scripts have run on Kimi K3.1 Pro alone** (2026-12-28: `texts.py`, `make_trunk.py`, `type_rules.py`, `table.py`, and `bench.py`'s `answers`, `ref`, `control` and `score:NAME`; the pass itself was started by hand with `bench.py`'s own line and the copies' flag, before `--save-every`). They are MiMo's bench of 2026-12-23 made general: `table.py` reproduces its table from its scores and `matrix.py clean` its matrix byte for byte. With a prompt pool, a micro-batch in which nothing is scored aborts on a graph that drops the other rows before its last layer's experts (Qwen3's; not Kimi's): Qwen3-30B's control at 256 did, on the CPU.
- `matrix.py trend` reproduces Kimi's figures from its copies; `halves` and `regret` are the night's scripts made into one tool and have run on small files only.
- What a text of another kind would do to Kimi's matrix: the halves share their kinds of text.
- A part made from the original weights in place of Q8_0, and how a requantised part does on a real task.
