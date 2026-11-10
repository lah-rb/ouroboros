# The p31 Assign Demo

A page for inspecting p31 (`p31-c7-xml9-r56-s2a`, PROCEDURE §31a): p30-s2a's recipe with one row added, the assign row —
given the species, mark which bands of the block are its own, one 0 or 1 a band (`<assign id="k" content="bands">`, xml9).
It sits beside `rl_base_demo/` (the xml8 base and the RL endpoints) and `xml7_demo/`. Local only: open **`p31-assign.html`**
in a browser. One self-contained file with the fonts and the data inside; it works offline. `#assign`, `#chain` and the other
tab names open that tab directly.

## What it shows

- **Findings.** Six headline rates; the pre-registered bars of §31a against p30-s2a with their verdicts; what each row
  kind trains and its share of the xml tokens (the assign rows 22.8 %: each carries the whole sample as its prompt);
  the general bench with the full-MMLU answer letters (the anneal swung the model's answers to B); the operator's §31
  example written out with the model's mask in the blank.
- **The assign row** on gold prefixes: the rates by slot and by the minor phase's share beside the all-ones floor and
  p30-s2a's untrained control; per card, each slot's block with the model's mask laid over it, coloured by the gold owners
  (own and marked, another's and left, own but left, another's but marked), the mask beside the gold, the prompt.
- **Names & the stop:** the first species by set, p30-s2a against p31-s2a (the identification the assign rows cost); per
  card, the name rows on gold prefixes and the stop after the last name.
- **The read** (LIBS lines → elements) and **the facts** (species → formula / elements, formula → elements).
- **The chain:** every card through three chains, step by step (<kbd>→</kbd> <kbd>←</kbd> step, <kbd>↑</kbd> <kbd>↓</kbd>
  sample, <kbd>Esc</kbd> show all) — the model's own assignment with each later name asked fresh on the remainder (the
  trained row), the same with the earlier names declared (the ruled form; xml9 never trained that row, and the model stops
  there), and the recall check (code claims the bands of each recalled name) — with the full-set rates of each chain and
  p30-s2a's beside.

The rates are the readout's full sets (PROCEDURE §31a: `bench/xml9/assign_*`, `chain_p31-s2a_mf2_s{1,2,3}.assign[_fresh].jsonl`,
`bench/xml8/chain_p3{0,1}-s2a_mf2_s{1,2,3}.s1prose.jsonl`, `bench/lineage/matrix_p3{0,1}-s2a_s1.jsonl`, the bench / copy /
full-MMLU outputs). The cards are `rl_base_demo/cards.json` (the mf2 seed-1 draw, 51 samples, the operator's §31 example
first), rerun live on the model's Q8 for this page.

## Rebuild

```sh
cd dev/rock_olmo
./.venv/bin/python p31_demo/precompute.py --device 1      # under a minute on one card; needs the readout on file and the Q8
python3 p31_demo/build_page.py
chromium --headless=new --disable-gpu --dump-dom "file://$PWD/p31_demo/p31-assign.html#smoke" | grep -o "<title>[^<]*"   # every tab, card and chain rendered
```

The pattern functions are tested in `tests/test_p31_demo.py`.
