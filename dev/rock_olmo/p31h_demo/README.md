# The p31h Chains Demo

A page for two questions about §31g (r62 = `p31h-c7-xml10-r62-s3`, direct GRPO over r61; r63 its repeat). The first:
do the names past three declared differ from the names before (the operator, 2026-11-20: "the picture should look
similar to the ones it named before")? The second, on seeing the first answered: "Are the named bands not being
cleared after assignment? ... How does it act if it is only shown the last two phase rows?" Local only: open
**`p31h-chains.html`** in a browser. One self-contained file with the fonts and the data inside; it works offline.

**r66 added, 2026-11-22** (the operator: "Can you work the r66 result into the p31h chains demo?"). r66 =
`p31l-c7-xml11-r66-s2a` (§31m: the diff to 50 visits a mineral and 100,000 facies first-name rows over r64's held end,
annealed; no RL) is asked the same steps as a fourth model, beside the annealed base r61. The ten samples stay the
ones chosen on r62 (`precompute.PICKED_ON`).

## The two views (the Block toggle)

- **Whole, names declared.** The declared-slot row: every band stays in the prompt and the list of names grows by one
  gold name a step. No assignment, nothing cleared. This is the form the RL stage trained.
- **Cleared, asked fresh.** The same step with every band a removed mineral owns taken out (a band it shares with a
  later mineral goes with it), no name listed, slot 1 blank, the elements line cut to what the removed minerals do not
  explain: `multi_rows`' remainder row, what the fresh chain asks after a perfect assignment. Step 0 is the whole block.

## What it shows

- **The comparison.** With two minerals left and with the last one left, at five and seven minerals: a mineral still
  left named, whole against cleared, for r61, r62, r63 and r66. The whole block is what overwhelms the model (r61 and
  r66 0 – 1 %, the count stop; r62 5 – 37 %); cleared, the late names are the easy ones (67 – 91 % with LIBS).
- **Six notes** with the numbers (they follow the Form toggle): nothing is cleared in the declared rows; cleared, the
  late names are easy; the model is not looping (the probe declares the gold name, so the mineral it named is still
  due, and a right answer is ANY mineral still due — hence steps right against distinct minerals named); what stays
  hard is the crowded block (the first names of a large sample), which sets the fresh chain on its own; the invented
  names fit nothing; and **r66 on these blocks**: its first name was trained on rocks (right on 91.3 % of held-out
  rocks with LIBS, r61 77.1 %) and does not carry here — the first name on the whole block 72 % against r61's 75 % at
  two to seven minerals (−3.3 points, −6.3 … −0.4, paired by sample: §31m's F3), −5.0 at four to seven; cleared with
  two and more left −2.9 (−5.1 … −0.6), the last one level; it stops by the count on the whole block as r61 does, and
  its fresh chain names 39 / 19 % of the minerals at five / seven (r61 41 / 17). A reading made after the result: a
  block here shows 25 to 56 bands at four to seven minerals, a facies row never more than 16.
- **The grid** for the view, one a model (four sit two by two): the greedy answer names a mineral still due / still in the block, by the minerals in the
  sample (rows, 2 – 7) and the names declared / minerals removed (columns), with the stop and invented-name rates.
- **Ten samples**, chosen on r62 with LIBS on the whole block: at five minerals the three it is right on at most steps
  and the three at fewest, at seven two and two (ties by the tuple's number). For each, in the view:
  - its minerals in the order they are declared / removed, with their elements, the bands only they own and their
    strongest band (point at a row to light its bands in the plot);
  - one row a step: what is still due / left in the block, the bands unexplained / shown, each model's greedy answer
    (green: a mineral still due, or the stop when none is; red: a mineral not in the sample, or a stop too early;
    amber: one already declared / removed; grey: not a mineral of the pool) and, in the last row, its steps right
    against the distinct minerals it named;
  - for the selected step: the block as sticks (whole: a declared mineral's bands grey, the unexplained ones blue,
    shared ones amber; cleared: the bands shown blue, the removed ones dashed), **the prompt as sent**, indented, with
    the blank marked, and every model's greedy answer and its 8 samples at temperature 1 with their counts. A named
    answer carries how many of its strongest reference bands sit on an unexplained band; click it to lay those
    reference bands over the plot;
  - the chains on their own, no gold name fed back: the fresh chain (own names, own assignments clearing the block;
    every model) and the declared chain (own names declared on the whole block; r61, r62 and r66 — not run for r63).

## Where the numbers come from

- The grids, the comparison, the notes and every greedy answer: the §31g checks' rows on file,
  `bench/xml10/rl_preflight*_<label>.<form>.jsonl` (`multi_rows.py`), the 100 registered tuples at each size.
- The cleared asks: the remainder rows of the same files (`multi_rows.remainder_keep` is the one rule for what is
  kept; the page asserts the cleared block is the whole view's unexplained bands). The chains on their own:
  `bench/xml10/chain_scaling_<label>.<form>.jsonl` and `chain_scaling_declared_<label>.<form>.jsonl`.
- r66's note: each model against r61 on the same asks, paired by ask with a 95 % interval (`precompute.pairs`, by
  `element_removal.versus`: the first name on the whole block at two to seven minerals and at four to seven; the
  cleared asks with two and more left and with the last one left); the facies rate from the facies probe's rows
  (`bench/xml10/facies_probe_<label>.jsonl`, by the form); the bands a block shows from the rows' `n_bands`; the facies
  rows' cap from `facies.CAP`.
- The 8 samples a step: `precompute.py --sample` runs the models on the ten samples' prompts in both views
  (bf16, the rows' own prompts) and writes `samples.json`; it runs only the prompts the file lacks (`--fresh`: all).
  That run's greedy differs from the rows on file on a few steps (a bf16 near-tie turns with the batch); the page
  shows the rows on file, so the samples and the grid agree with the reports.
- The samples themselves: `chain_scaling.pool_and_tuples` (seed 1) and `mix_sample` (the leader at twice each other
  mineral's share, 8 bands a mineral), the prompts `probe_xml7.slot_prompt8` with the gold names declared.

## Rebuild

```sh
cd dev/rock_olmo
# a model added to precompute.MODELS needs its rows on file first: multi_rows.py --run and chain_scaling.py --run
# (both forms; the readouts of a run write them) and, for the declared chain, per form:
./.venv/bin/python chain_scaling.py --declared --form libs --model <name> --label <label> --device 0 --port 8171
./.venv/bin/python p31h_demo/precompute.py --sample --device cuda:0   # minutes on one card; writes samples.json
./.venv/bin/python p31h_demo/precompute.py                            # demo.jsonl, no GPU
python3 p31h_demo/build_page.py
```

The pure functions are tested in `tests/test_p31h_demo.py`.
