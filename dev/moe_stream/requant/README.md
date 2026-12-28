# A streamed model's always-on part at fewer bits, with an importance matrix

The procedure is step S12 of `llmvp/configs/reference.yaml`; this file has the commands in order and what MiMo-V2.6-Pro measured (2026-12-23). Python is `llmvp/.venv/bin/python`. The steps marked *cards* need both, with LLMVP stopped and the RAM cache's size plus 8 GiB truly free.

| | command | |
|---|---|---|
| 1 | `texts.py --config C --calibration FILE ... --score FILE:CHUNKS ... --out DIR` | `calibration.txt`, `calibration.json` (its tokens), `score.json`; refuses shared text |
| 2 | `bench.py --config C --dir DIR imatrix` | *cards*; `matrix.gguf`, `matrix.gguf.experts.tsv` |
| 3 | `matrix.py clean DIR/matrix.gguf DIR/clean.gguf` | leaves out tensors whose input was all zero |
| 4a | `type_rules.py --trunk TRUNK_PART1 --types FILE ... --bin TREE/build/bin` | a type file against the headers: every tensor by one rule, the size by role, `llama-quantize --dry-run` the same; seconds |
| 4 | `make_trunk.py [--source GGUF_DIR] --pack PACK --work WORK --name NAME --types types/attn_q5_k.txt --base TYPE --imatrix DIR/clean.gguf --bin TREE/build/bin` | one a candidate; CPU |
| 5 | `bench.py --config C --dir DIR --trunks WORK answers ref control score:NAME ...` | *cards*; `DIR/scores/*.npz` |
| 6 | `table.py DIR [--size ARM=PATH] [--pair ARM:OTHER]` | each arm against the control |
| 7 | `../split/variant.py (--source GGUF_DIR \| --pack PACK) --trunk WORK/NAME --out NEW_DIR` | the chosen one as a model of its own; the original's pack serves it |

`types/kimi_*.txt` name each always-on tensor of Kimi K3.1 Pro once, what stays as published included, so `make_trunk.py` holds `llama-quantize` to them (2026-12-28: 62.43 GB to 38.39 with attention and KDA at IQ4_XS, to 44.05 at Q5_K, to 33.51 with the shared experts and the routed projections at IQ4_XS too: the one the planned card slots fit beside, reference.yaml S6). The first files, MiMo's, end in `.*=`: the first match wins.
`matrix.py compare A B` holds two passes over the same tokens together: the check of a matrix, since the pass's own perplexity says nothing.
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

## Not known

- **These scripts have not run on the cards in this form.** They are the bench's of 2026-12-23, made general. `table.py` reproduces its table from its scores and `matrix.py clean` its matrix byte for byte; `texts.py`, `score.py` and `make_trunk.py` were rehearsed on small models on the CPU; `bench.py` ran first on 2026-12-28, with `--cpu`: Qwen3-30B in tiers, every step but `score:NAME` (until 2026-12-26 it did not even start on the venv's Python 3.11). It places the model as the config says since then, for one that takes no tensor split. With a prompt pool, a micro-batch in which nothing is scored aborts on a graph that drops the other rows before its last layer's experts (Qwen3's; not Kimi's): the control at 256 did.
- A part made from the original weights in place of Q8_0, and how a requantised part does on a real task.
