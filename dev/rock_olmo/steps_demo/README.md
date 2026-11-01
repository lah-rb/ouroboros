# Sorting a Spectrum

A page that shows the stepwise sort (xml4, PROCEDURE §26f and §27) one model call at a time, on samples from the step readout. It sits beside `candle_demo/`, which asks its questions in the record and sample formats (xml1 and xml2). An xml4 model fails those questions on format, not knowledge (PROCEDURE §27b, "The demo set on p27b"). This page asks in the model's own format.

Open **`steps-demo.html`** in a browser. It is one self-contained file with the fonts and the data inside, and it works offline.

## What it shows

- **The five steps**, with who does each: read the LIBS lines into an element set (model), count the minerals (model), fill the strongest unclaimed mineral's bands (model), subtract the claimed bands (code), and name each group by a lookup (model).
- **Headline rates.** The selected model's numbers come from the step readout's full probe sets (`bench/xml4/steps_<model>_{a,b}.jsonl`), with the other models' beside them. The LIBS-alone tile is the element class right (operator, 2026-10-31: the exact bar on shared element sets is retired, since elements alone cannot separate species that share a set); the LIBS-alone sample cards keep the exact verdict and note the set's crowd.
- **Samples by kind:** one mineral, readings with impurities, mixtures at 90 / 10, 75 / 25 and 50 / 50, Raman + LIBS, LIBS alone, and real spectra. Each kind is a fixed random draw of 4 per readout condition, so successes and failures appear as often as the readout says they do.
- **One sample's walkthrough:**
  - the observed bands, drawn to scale and coloured by the mineral each belongs to (split bars are shared bands, dashed bars are impurities);
  - then every call in order, each with its grade.

  Each call opens to its exact prompt, shown as the xml4 document with the model's answer in the blank. Fills are graded band by band against the corpus's own target (`corpus_xml4.steps`: the strongest phase first, and a shared band goes to the earlier phase). Green means claimed and right, red claimed and wrong, a dashed outline should have been claimed.
- **Presenting:** **Step through** reveals the calls one at a time. Use <kbd>→</kbd> or <kbd>Space</kbd> for the next step and <kbd>←</kbd> to go back, <kbd>↑</kbd> <kbd>↓</kbd> to change sample, and <kbd>Esc</kbd> to show every step.

## Rebuild

```sh
cd dev/rock_olmo
./.venv/bin/python steps_demo/precompute.py --per 4 \
    --model "p28-s2a=p28 (xml5, one-epoch anneal)=~/models/rock-olmo/p28-c7-xml5-r45-s2a/final" \
    --model "p27b=p27b (final chain)=~/models/rock-olmo/p27b-c7-xml4-r44-s2a/final" \
    --model "p26f=p26f=~/models/rock-olmo/p26f-c7-xml4-r42-s2a/final=raw-libs"     # ~30 s a model on one card
python3 steps_demo/build_page.py
```

- **`precompute.py`** runs `probe_steps.drive` with its trace on: HF transformers, bf16, greedy decoding, with the readout's token caps. The first model listed is the one the page opens on. `raw-libs` runs a model in p26f's format, with no read step and the raw LIBS block in the count and the lookups. An xml5 model (p28) is asked in the same step syntax: xml5 changed what the corpus shows (the instrument's floor, four own bands a phase, the fact row), not the step documents.
- **The headline tiles** need the model's readout on the step readout's own sets, `bench/xml4/steps_<key>_{a,b}.jsonl` (`probe_steps.py --sets single,impsingle,mixture,sortmix` and `--sets real,realmix,modality,lookup`, as `~/tmp/p28_demo.sh` ran them for p28); a model without them shows blank tiles.
- **`build_page.py`** inlines `template.html`, `steps.jsonl` and the spectra demo's IBM Plex fonts. With `--artifact PATH` it also writes the page without its document wrapper.
