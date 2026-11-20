# The p31h Chains Demo

A page for one question about §31g (r62 = `p31h-c7-xml10-r62-s3`, direct GRPO over r61; r63 its repeat): do the names
past three declared differ from the names before (the operator, 2026-11-20: "the picture should look similar to the
ones it named before")? Local only: open **`p31h-chains.html`** in a browser. One self-contained file with the fonts
and the data inside; it works offline.

## What it shows

- **The grid.** For r61, r62 and r63: the greedy answer names a mineral still due, by the minerals in the sample (rows,
  2 – 7) and the names declared (columns, 0 – 6), with the stop and invented-name rates under each figure and the
  last-mineral step outlined. Read along a row: at a fixed sample size r62's naming falls gently from one name declared
  to three and four, and the drop is at the last mineral. The pooled "past three" figure mixed sample sizes. Four notes
  above the grid carry the numbers (they follow the form toggle); the second is the answer to the question: a right
  answer is any mineral still due, and over a sample's steps the right answers are mostly **one mineral named again**
  (r62 with LIBS at seven minerals: right at 1.9 of 7 steps, 1.1 distinct minerals).
- **Ten samples**, chosen on r62 with LIBS: at five minerals the three it names most of and the three it names fewest
  of, at seven two and two (ties by the tuple's number). For each:
  - its minerals in the order the names are declared, with their elements, the bands only they own and their strongest
    band (point at a row to light its bands in the plot);
  - one row a step, k = 0 … n names declared: what is still due, how many bands no declared mineral owns, each
    model's greedy answer (green: a mineral still due, or the stop when none is; red: a mineral not in the sample, or a
    stop too early; amber: one already declared; grey: not a mineral of the pool) and, in the last row, its steps right
    against the distinct minerals it named;
  - for the selected step: the block as sticks (a declared mineral's bands grey, the unexplained ones blue, shared ones
    amber), **the prompt as sent**, indented, with the blank marked and the bands coloured the same way, and every
    model's greedy answer and its 8 samples at temperature 1 with their counts. A named answer carries how many of its 8
    strongest reference bands sit on an unexplained band; click it to lay those reference bands over the plot;
  - the declared chain as r61 and r62 ran it on their own names (`chain_scaling --declared`; not run for r63).

## Where the numbers come from

- The grid, the notes and every greedy answer: the §31g checks' rows on file,
  `bench/xml10/rl_preflight*_<label>.<form>.jsonl` (`multi_rows.py`), the 100 registered tuples at each size.
- The 8 samples a step: `precompute.py --sample` runs the three models on the ten samples' prompts (bf16, the rows'
  own prompts) and writes `samples.json`. That run's greedy differs from the rows on file on a few steps (a bf16
  near-tie turns with the batch); the page shows the rows on file, so the samples and the grid agree with the reports.
- The samples themselves: `chain_scaling.pool_and_tuples` (seed 1) and `mix_sample` (the leader at twice each other
  mineral's share, 8 bands a mineral), the prompts `probe_xml7.slot_prompt8` with the gold names declared.

## Rebuild

```sh
cd dev/rock_olmo
./.venv/bin/python p31h_demo/precompute.py --sample --device cuda:0   # minutes on one card; writes samples.json
./.venv/bin/python p31h_demo/precompute.py                            # demo.jsonl, no GPU
python3 p31h_demo/build_page.py
```

The pure functions are tested in `tests/test_p31h_demo.py`.
