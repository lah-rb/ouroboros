# The xml6 Audit

A page that audits every behaviour p28c (`p28c-c7-xml6-r47`, PROCEDURE §28c) was trained on, asked exactly as it was trained. It sits beside `steps_demo/` (the xml4 sort) and `candle_demo/` (the record and sample formats). Local only: open **`xml6-audit.html`** in a browser. It is one self-contained file with the fonts and data inside, and it works offline.

## What it shows

- **Findings.** Six headline rates, then flags computed from the full probe sets when the page is built: a *wall* is a pre-registered hypothesis that failed, *polish* a narrower defect with a clear target, *holds* a behaviour that works. Beside them, the rows an epoch and the token share of each row kind in the budget corpus, and one sample written out whole.
- **One tab per row kind:** Read (LIBS lines → element set), Facts (species → elements, species → formula), Count, Slots (naming each phase on the mixed block, the clean key), Labels (one band's phase id given the declared phases), Recall (name → bands). Each tab has the readout's rates, a table of what a wrong answer *is* on the full sets, and sample cards with the exact prompt, the raw output and the gold.
- **The chain:** the driver end to end on one sample at a time (read → count → declare each phase → label every band → group in code), drawn to scale, with step-through controls (<kbd>→</kbd> <kbd>←</kbd> step, <kbd>↑</kbd> <kbd>↓</kbd> sample, <kbd>Esc</kbd> show all).

The rates are means over the readout's three floored seeds at scale 2 (`bench/xml6/slots_<key>_s{1,2,3}.jsonl`, the composition probe `bench/xml6/composition_<key>.jsonl`), with p28b-s2a and p27b beside where a step is comparable (`bench/xml5/steps_*_s{1,2,3}.jsonl`). The cards are a fixed random draw from the floored seed-1 sets, rerun live by the precompute: each step on gold inputs (the count; slot k given the gold names before it; every band's label given the gold slots) and the chain on the model's own answers.

## Rebuild

```sh
cd dev/rock_olmo
./.venv/bin/python xml6_demo/precompute.py --model "p28c-s2a=p28c (xml6, the standard anneal)=~/models/rock-olmo/p28c-c7-xml6-r47-s2a/final"   # ~30 s on one card
python3 xml6_demo/build_page.py
```

`precompute.py` needs the model's readout on file (`probe_slots.py` floored seeds 1–3 and `probe_composition.py --format xml6`, as `~/tmp/p28c_chain.sh` ran them). The pattern functions are tested in `tests/test_xml6_demo.py`.
