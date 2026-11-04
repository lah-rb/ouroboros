# The xml7 Chain Demo

A page for inspecting p28d (`p28d-c7-xml7-r48`, PROCEDURE §28d): every shape it was trained on, the "+" asks it never saw, and the chain that strings the shapes together with the code's checks between the model's calls. It sits beside `xml6_demo/` (the xml6 audit) and `steps_demo/` (the xml4 sort). Local only: open **`xml7-chain.html`** in a browser. It is one self-contained file with the fonts and data inside, and it works offline.

## What it shows

- **Findings.** Six headline rates and flags computed from the full probe sets against the pre-registered bars (*holds*, *polish*, *wall*); the rows an epoch and the token share of each row kind; the species geometry along the lineage (`probe_species_geometry.py`); one row written out.
- **One tab per trained shape:** Read & lines (LIBS lines → elements, element → lines), Slots & the stop (bands → species on gold prefixes, the reserved `<|extra_id_0|>` after the last name, early stops by band count), Recall & elements → bands (with the clean key), Bands → elements, Facts (species → formula / elements, formula → elements; substituted formulas). Each tab has the readout's rates, what a wrong answer is, and cards with the exact prompt, the raw output and the gold.
- **The "+" asks:** the element line beside a slot, elements → species, lines → species, the triad, xml5's count and fill, each beside the trained shape it extends.
- **The chain:** one sample at a time, drawn to scale, with step-through controls (<kbd>→</kbd> <kbd>←</kbd> step, <kbd>↑</kbd> <kbd>↓</kbd> sample, <kbd>Esc</kbd> show all): the read, the slots until the stop, each name's recall and the bands it claims, the checks (four unclaimed bands overrule the stop; elements no name explains), slot 1 on what is left, the stop asked again, formulas and line checks. A two-mineral sample links to its with-LIBS twin. Below it, the chain's rates on the full floored sets for p28d and for the same driver through p28c's and p28b's own shapes (H5's baselines).

The rates are means over the readout's floored seeds 1–3 at scale 2 (`bench/xml7/{shapes,chain}_p28d-s2a_s{1,2,3}.jsonl`, `plus_p28d-s2a_s1.jsonl`, `chain_p28{c,b}-s2a_s{1,2,3}.jsonl`). The cards are a fixed draw from the floored seed-1 sets, rerun live on the model's Q8 GGUF through llama-server.

## Rebuild

```sh
cd dev/rock_olmo
./.venv/bin/python xml7_demo/precompute.py --model p28d-c7-xml7-r48-s2a --device 0   # a few minutes on one card
python3 xml7_demo/build_page.py
```

`precompute.py` needs the readout on file (`~/tmp/p28d_probe.sh` runs it) and the model's `final-q8_0.gguf` (`quantize_q8.py`). The pattern functions are tested in `tests/test_xml7_demo.py`.
