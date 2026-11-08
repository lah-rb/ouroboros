# GRPO configuration bench (2026-11-08 12:08)

r53's population and stream (`/home/lah-rb/models/rock-olmo/p30g-c7-xml8-r53-s3/run.json`), batch 32 × group 8, max_new 24, LoRA r32 over `p30b-c7-xml8-r51-s2a`; 20 steps a variant, the first 2 excluded; NVIDIA GeForce RTX 3090, one process a variant. Every variant draws the same prompts each step. An epoch at r53's design is 2646 steps.

## Exactness (one batch sampled by the old path; the grouped path against the per-completion path)

| read | old | new |
|---|---|---|
| loss | -0.000000 | 0.000000 |
| KL | 0.000000 | 0.000000 |
| grad norm | 1.09685 | 1.10333 |
| LoRA gradient cosine / norm ratio | | 0.999796 / 1.00000 |
| lp max / mean abs diff (mean abs lp 0.945) | | 0.10916 / 0.003306 |
| lp_ref max / mean abs diff (mean abs 0.945) | | 0.10916 / 0.003306 |
| greedy agreement generate vs shared prefill (256 held pair2 prompts) | | 98.4 % |

## Wall a step

| variant | what | s/step | t_gen | t_ref | t_pol | other | peak GiB | reward | signal | epoch (h) |
|---|---|---|---|---|---|---|---|---|---|---|
| A | r53 as run: --micro 16 --gen-chunk 8 | 17.42 | 5.13 | 3.29 | 8.93 | 0.06 | 14.2 | 0.558 | 0.26 | 12.8 |
| B | the defaults | OOM after 0 steps | | | | | 23.1 | | | |
| C | one prefill a prompt for sampling | 13.70 | 1.39 | 3.30 | 8.95 | 0.06 | 14.1 | 0.566 | 0.27 | 10.1 |
| D | one prompt pass a group for ref + policy, 8 groups a micro-batch | 7.67 | 5.20 | 0.69 | 1.78 | 0.00 | 15.6 | 0.563 | 0.29 | 5.6 |
| E | C + D, 8 groups a micro-batch | 3.83 | 1.38 | 0.68 | 1.76 | 0.00 | 15.6 | 0.565 | 0.27 | 2.8 |
| E128 | E, 16 groups a micro-batch | 4.28 | 1.70 | 0.68 | 1.85 | 0.04 | 23.1 | 0.355 | 0.44 | 3.1 |
| E256 | E, the whole step in one micro-batch | OOM after 0 steps | | | | | 23.1 | | | |

## Batch sweep at E (a design read: the same tokens an epoch in fewer, larger steps)

| batch | s/step | t_gen | t_ref | t_pol | peak GiB | prompts / h | epoch (h) |
|---|---|---|---|---|---|---|---|
| 64 | 8.46 | 3.34 | 1.42 | 3.70 | 16.0 | 27,243 | 3.1 |
| 128 | 15.37 | 5.50 | 2.74 | 7.13 | 15.8 | 29,984 | 2.8 |

Variants: A / B sample with generate (num_return_sequences = the group, the prompt prefilled once a sample) and score every completion as a full sequence; C prefills each prompt once and repeats its KV cache for the group (`sample_shared`); D runs each prompt once per group for the reference and the policy, the group's completions as one chunk against the cache (`group_logprobs`); E is both. t_gen includes the reward and the advantages; other is the batch building, the clip, the optimizer step and the bookkeeping.
