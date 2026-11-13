# The p31d Dose Demo

A page for inspecting §31d's staged-exposure result (r58 = `p31d-c7-xml10-r58-s2[-e025 / -e050 / -e075]` / `-s2a`, PROCEDURE
§31d): the continuation of p31b's held stage that raised 200 minerals to 500 … 5,000 appearances in two-phase mixtures,
read on the dose probe at seven checkpoints. It sits beside `p31_demo/` (the assign row itself). Local only: open
**`p31d-dose.html`** in a browser. One self-contained file with the fonts and the data inside; it works offline. `#dose`,
`#quarters`, `#minerals`, `#name` and `#cost` open that tab directly.

## What it shows

- **Findings.** Six headline numbers; the design in five steps; the pre-registered reads (D1 – D3, C1, N1, the standard
  reads, the facts, the general bench) against p31b-s2a with the registered rule's verdict; the reading; one probe mixture
  with every checkpoint's written assignment laid over the block.
- **The dose** between minerals: every staged mineral at the control and at the annealed endpoint, a dot a mineral with
  the level means joined (hover or ← → for a mineral, click or Enter to open it); beneath it the same columns as boxes
  and whiskers (the quartiles, the median, Tukey's whiskers, the minerals beyond them, the mean as a diamond) with the
  numbers in a table; the table by level; the slopes a doubling with their intervals and the rule; own bands missed and
  the other phase's bands claimed by level.
- **Quarter by quarter**, within minerals on held weights: the whole mask pooled by the appearances a mineral had at
  the read; one panel a level across the fork and the four quarter ends; the same exposure reached early or late in the
  stage (how much of the rise is time rather than appearances).
- **Minerals.** Each of the 200 staged minerals: its plan line, its whole-mask rate against its appearances, the table
  by checkpoint, and four of its probe mixtures — the block coloured by the gold owners, then one row a checkpoint with
  the bands it wrote (its own and written, the other's and left out, its own but left out, the other's but written), the
  names the two annealed endpoints' chains gave, and the prompt as sent (<kbd>↑</kbd> <kbd>↓</kbd> mineral,
  <kbd>←</kbd> <kbd>→</kbd> mixture).
- **The name & the chain:** the first name right and every phase named by level; the standard mf2 reads split by
  whether a staged mineral is in the sample; where the two-phase chains end.
- **Controls & cost:** the control pairs at every checkpoint; the general bench with full MMLU raw, position-debiased
  and by letter; the validation losses across the four quarters and the anneal; the lineage matrix ask by ask; the four
  quarter corpora and runs.

Every chart has its table beside it; a focused chart takes <kbd>←</kbd> <kbd>→</kbd>.

## Where the numbers come from

No model runs: `precompute.py` reads the files on record. The registered reads are `dose_report.tables` — the numbers
`bench/xml10/report_dose_p31d.md` prints. The rows on file carry no band positions, so the blocks are the dose probe's
samples rebuilt from `bench/xml10/dose_probe_pairs.json` (`probe_steps.build`, seed 1, the readout's flags) and matched
to the rows in file order (asserted on the names, the slot and the gold mask). The general bench is `bench/gpu` and
`bench/p27_s0_dense`; the losses and rates are the training logs under `~/tmp` (the page builds without them, with those
panels empty); the plan and the quarter manifests are under `~/corpora/rock-olmo-training/v7`.

## Rebuild

```sh
cd dev/rock_olmo
./.venv/bin/python p31d_demo/precompute.py      # about 15 s, no GPU
python3 p31d_demo/build_page.py
chromium --headless=new --disable-gpu --dump-dom "file://$PWD/p31d_demo/p31d-dose.html#smoke" | grep -o "<title>[^<]*"   # every tab, mineral and mixture rendered
```

The pattern functions are tested in `tests/test_p31d_demo.py`; `dose_report.tables` in `tests/test_dose_report.py`.
