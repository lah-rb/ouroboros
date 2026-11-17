# spectra-demo

A page that shows OLMo 2 1B models side by side on canned spectroscopy probes: Raman bands → mineral name, name → formula, name → Raman bands, polymorphs, and §26's multi-phase samples. The spectrum → name prompts are in §26's sample syntax (position-sorted `<band rel="…">` elements: the lookup and the chain, as `corpus_xml2` writes them); the record pairs are byte-identical to the §22l probes: FIM-wrapped stripped records with digit-spaced bands.

The page is one self-contained HTML file. The probes, the precomputed model responses and the fonts are inside it. Live inference with the candle server is optional.

## Open the page (no install)

Open **`spectra-demo.html`** in Chrome, Edge or Firefox, on Windows, macOS or Linux. You can double-click it or drag it onto a browser window.

- It works offline. Opened from disk, it makes no network requests.
- The status pill says **Precomputed · inlined**: the responses built into the file.
- **Load responses…** shows the responses from another `.jsonl` file, for example one generated after the page was built. You can also drop the file onto the page. The pill then names the file.
- Models, labels, order and the highlighted model come from the responses file.
- `?models=k1,k2` picks and orders the models shown; unknown keys are ignored. Example: `spectra-demo.html?models=base,p26b#polymorphs`. To add a query on Windows, paste a `file:///C:/Users/<you>/Downloads/spectra-demo.html?models=base,p26b` URL into the address bar.
- Deep links open a view directly: `#polymorphs`, `#name>bands`, `#formula>name`, `#try`, `#training`.
- **How it was trained** shows the corpus (the scraper's paper funnel, the stage-1 sources) and the four training stages with real training examples. It appears when the page was built with `training_story.json`.
- **Raman bands → name** asks in the sample syntax of stage 3 (since 2026-10-27): one phase's group, the species' six strongest bands position-sorted with their intensities, then `<species>` to fill (the lookup row the corpus trains). **Bands + LIBS lines → name** is the chain: the sample's observed Raman and LIBS blocks, and the model writes the phase (its bands and elements, then the name). With a cue set, that tab compares the chain from the Raman block alone with the chain from both blocks on every trained species. **Name → Raman bands** keeps the record form: the sample syntax has no row that asks for a spectrum from a name, and the model writes none when asked that way.
- **Polymorphs** and **Formula → name** show, under each answer for a species that shares its formula with others, the model's own odds among those twins (precomputed; a live run shows only its greedy answer).
- **Sample → phases** and **Sort the bands** (the "Samples (stage 3)" group, from `sample_probes.json`) show §26's task as a grid: one column per observed band in position order (the jumble the model saw, with intensities), then a strip per gold phase marking the bands it owns and a strip per model answer marking what it claimed (green where the band belongs, red where it does not, hollow where it was missed): the whole chain of phases, or one phase's group when the phases before it are given. Singles, readings with an impurity, LIBS-only samples, two-mineral mixtures at 75 / 25 and 50 / 50, and real two-phase samples from corpus papers.
- **Live demo** runs the model in the browser itself: the candle backend compiled to WebAssembly travels inside the page, and a quantized `.gguf` is loaded into it (fetched from `models/` beside a served page, or chosen as a file). Its examples are not precomputed: press Run and the answer is written token by token. See **Live mode** below.

## Live mode (optional)

Live mode runs a model on the spot, two ways:

1. **In the browser (the Live demo tab).** The page carries the engine (`page/spectra.wasm` + `page/wasm_engine.js`, built by `wasm/build.sh` and inlined by `build_page.py`: the same `qolmo2` / `qnn` code the server runs, single-threaded, SIMD128). It needs a `.gguf`: a page served over http(s) fetches `models/<file>` for the featured model when that file is there (put or link the `.gguf` under `static/models/`; `spectra-demo serve` and any static server will do), and any page lets you choose a `.gguf` file. The file is read into the browser's memory once, in its quantized form (1.6 GB for Q8_0, so a 64-bit browser with that much to spare). Generation runs in a worker thread, so the page stays responsive; a browser that will not make a worker from an unserved page runs it in the page's thread. It is single-threaded: a short probe takes a few seconds, a long LIBS or sample prompt 20–30 s on a desktop core (~0.1 s a prompt token), and the text streams as it is written; a prompt that shares a prefix with one of the last six generations reads only the tokens after it (the cached keys and values, `n_cached` in the result). The answers are byte for byte the server's (verified in headless Chromium on every Live demo example). The module is wasm32 (SIMD128, bulk memory; one memory of at most 4 GiB, enough for the 1.97 GB the Q8_0 model holds) and uses none of the WebAssembly 3.0 additions: memory64 would only matter for a model over 4 GiB and needs a nightly Rust target; relaxed SIMD would need kernels written for it; and threads (not part of 3.0), which would split the prefill across cores, need a cross-origin-isolated page, i.e. COOP / COEP headers a plain static server does not send.
2. **The model server** (`spectra-demo serve`), for a CUDA or Metal machine on the LAN: the page served from it runs every model it holds, and a model loaded in the browser takes precedence for its key.

For the server you need this folder (without `target*/`) and one quantized `.gguf` per model:

- `~/models/spectra-demo/olmo2-1b-p26b-q8_0.gguf` (1.6 GB; registry name `olmo2-1b-p26b-c7-xml2-r39-s2a-q8_0.gguf`, a symlink): the featured model since 2026-10-27
- `~/models/spectra-demo/olmo2-1b-p23s1-q8_0.gguf` (1.6 GB; `p23-c7-xml1-r17-s1`, stage 1)
- `~/models/spectra-demo/olmo2-1b-base-q8_0.gguf` (1.6 GB)
- `~/models/spectra-demo/olmo2-1b-v3l-q8_0.gguf` and `olmo2-1b-p23s2-q8_0.gguf`: the earlier featured models (`p22l-c6-xml1-r16-s2`, `p23c-c7-xml1-r18-s2a`), kept for `?models=` comparisons with an older responses file

Each `.gguf` carries its own config and tokenizer. **Use the same `--model` keys as the responses file.** The page runs live only the models that both the server and the responses file know. The inlined responses use `base`, `p23s1` and `p26b`.

### Windows (PowerShell)

Install Rust once from <https://rustup.rs> (the default MSVC toolchain; the installer offers the Visual Studio C++ build tools). Then, in this folder:

```powershell
cargo build --release
.\target\release\spectra-demo.exe serve `
    --model "p26b=$env:USERPROFILE\models\spectra-demo\olmo2-1b-p26b-q8_0.gguf" `
    --model "p23s1=$env:USERPROFILE\models\spectra-demo\olmo2-1b-p23s1-q8_0.gguf" `
    --model "base=$env:USERPROFILE\models\spectra-demo\olmo2-1b-base-q8_0.gguf"
# open http://127.0.0.1:8080/
```

- Copy the real `olmo2-1b-p26b-q8_0.gguf`, not the `p26b-c7-…` name: that one is a symlink and does not survive a zip or a USB stick.
- NVIDIA GPU: `cargo build --release --features cuda`. This needs the CUDA Toolkit (`nvcc` on `PATH`) besides the MSVC build tools. Without it, the CPU build is fine: about 2 s per probe.
- Quote each `--model` value as above, so PowerShell passes `key=path` as one argument.

### macOS and Linux

```sh
cargo build --release                    # CPU. Apple Silicon: --features metal. NVIDIA: --features cuda
./target/release/spectra-demo serve \
    --model p26b=$HOME/models/spectra-demo/olmo2-1b-p26b-q8_0.gguf \
    --model p23s1=$HOME/models/spectra-demo/olmo2-1b-p23s1-q8_0.gguf \
    --model base=$HOME/models/spectra-demo/olmo2-1b-base-q8_0.gguf
# open http://127.0.0.1:8080/
```

### How the server behaves

- `rust-toolchain.toml` pins Rust 1.90; rustup fetches it on the first build.
- The server picks the device itself (CUDA, then Metal, then CPU). `--device cpu` overrides.
- RAM is about 2.5 GB per model on CPU.
- It serves the page from `static/`. Without `--static <dir>`, it looks for `static` in the current folder, then next to the executable, then two folders above it (`target/release/`). It prints which folder it used.
- It listens on 127.0.0.1 only. `--host 0.0.0.0` shares it on the network; Windows then asks for a firewall exception.
- In live mode the pill says **Live · cuda · Q8_0** (device and quantization). Cards still open on the precomputed responses. **Run** and **Run all** replace them with live output; `?autorun` runs every visible card on load.
- A `responses.jsonl` placed in the served folder, next to `index.html`, replaces the inlined responses without a rebuild. A missing file is skipped.

## Responses file (JSONL)

One JSON object per line. Line 1 is the meta line:

```json
{"type":"meta","built_at":"2026-10-19T21:00:00","runtime":"HF transformers, bf16, greedy","featured":"p23s2",
 "models":[{"key":"base","label":"OLMo 2 1B base","source":"base","rates":{"bands>name":0.0,"name>formula":0.0,"name>bands":0.0},"n_species":60},
           {"key":"p23s2","label":"p23 stage 2","source":"<path or registry name>","rates":{"bands>name":0.9,"name>formula":0.8,"name>bands":0.92},"n_species":60}]}
```

The meta line is shown wrapped here; in the file it is one line.

- The order of `models` is the display order.
- `featured` gets the accent colour and the large number in the rate tiles.
- `rates` are fractions (0–1) of HITs over the validation set. `n_species` labels the footnote ("60 trained species").
- precompute.py also writes `path`, `counts` (`[hits, n]` per pair) and the run settings. The page ignores extra fields.

Then one line per canned probe and model:

```json
{"type":"response","model":"p23s2","probe":"Calcite:bands>name","text":"Calcite","answer":"Calcite","status":"HIT"}
```

`text` is the raw generation, `answer` the extracted fill, `status` is `HIT`, `NEAR` or `MISS` (demo_scoring.judge). Probe ids are `<species>:<pair>` from `probes.json`. A canned formula → name or bands → name row for a species with polymorphs also carries `"candidates": {"Aragonite": 0.61, "Calcite": 0.39}`: the model's odds among the twins (log P(name) per polymorph, as `probe_notation` scores whole names, normalised over them). The page shows them under the answer; a live run shows only its greedy answer.

**The cue set (optional).** One model's answers for every trained species, from the bands alone and from bands + LIBS lines (`cue_probes.json`; the measured form since 2026-10-27: every element's lines at 10,000 K, unlabeled). With it, the **Bands + LIBS lines → name** tab compares the two cues for that model; without it, the tab shows the models side by side.

- Rows: `{"type":"response","set":"cues","model":"p23s2","probe":"cues:Apjohnite:bands+lines>name","text":"Apjohnite","answer":"Apjohnite","status":"HIT"}`, two per species.
- Meta: `"cue_set": {"model":"p23s2","n_species":1666,"counts":{"bands_hit":…,"lines_hit":…,"rescued":…,"hurt":…,"both_miss":…,"both_hit":…}}`. Rescued means bands alone miss and bands + lines HIT; hurt is the reverse. NEAR counts as a miss.
- build_page.py inlines the cue rows as one compact line per model, without the raw text: `{"type":"cue_rows","model":"p23s2","pairs":[…],"rows":[["Apjohnite","Halotrichite","MISS","Apjohnite","HIT"],…]}`. The page reads both forms.

**The sample set (optional).** Every model's answers to `sample_probes.json`: rows `{"type":"response","set":"samples","model":"p26b","probe":"samples:mix:Calcite+Quartz:0.5:sample>phases","text":…,"answer":"Calcite","status":"NEAR","detail":{…}}` (probe ids `samples:<sample id>:sample>phases` and `samples:<sample id>:sample>group:<k>`), kept whole: the page parses the text itself (`probe_lib.js` mirrors `demo_scoring.judge_sample`). The meta line's `samples.per_model` counts HIT / NEAR / MISS per pair and model.

Where the page gets its responses, first match wins:

1. a file chosen with **Load responses…** or dropped onto the page;
2. `responses.jsonl` next to the page, when it is served over http(s);
3. the copy inlined at build time.

## Scoring (the demo's accounting, `demo_scoring.py`)

The page scores what a reader would call right or nearly right. The research probes keep their pre-registered rules (`probe_chains.score`, `probe_scoring.score`), so the demo's rates are not PROCEDURE's.

| pair | HIT | NEAR | MISS |
|---|---|---|---|
| bands → name (the lookup) | the name in the blank (a name with a parenthesis, e.g. Monazite-(Ce), included) | the name elsewhere in the answer | anything else |
| bands + lines → name, and the cue set's Raman-only condition (the chain) | the species named by the one phase written | the species named first, then phases that are not there; or the name elsewhere | anything else |
| formula → name | the name in the blank | **a polymorph twin** (same composition: aragonite for calcite), or the name elsewhere | anything else |
| | the page also shows, under the answer, the model's own odds among the twins (`candidates`: precomputed whole-name probabilities, normalised over the species that share the formula) | | |
| name → formula | the formula in the blank | **the formula anywhere in the generation**, in any notation (Fe2O3 for Fe3+2O3, FeS₂ for Fe(S2)), or **spelled out** (titanium dioxide) | anything else |
| name → bands | **all four** reference bands within ±10 cm⁻¹, one-to-one | some of them | none |
| sample → phases | every phase of the sample named and nothing else (order free) | the strongest phase named first, the set wrong | anything else |
| sort the bands (phase k, forced) | exactly the phase's bands claimed | precision and recall both ≥ ½ | anything else |

Rates are % correct with **a NEAR worth half a HIT**. `page/probe_lib.js` mirrors every rule for live runs, and `node test_probe_lib.js` fails if the two disagree on any stored response. After a rule change, `precompute.py --rescore` re-judges the stored generations without running a model.

## Rebuilding

```sh
cd dev/rock_olmo
# 1. Responses: every canned and validation probe, per model (GPU, HF transformers, bf16, greedy).
#    --model is KEY=LABEL=PATH; PATH is a checkpoint dir or a registry name. The order is the display order.
./.venv/bin/python candle_demo/precompute.py \
    --model "base=OLMo 2 1B base=base" \
    --model "p23s1=p23 stage 1=p23-c7-xml1-r17-s1" \
    --model "p26b=p26b stage 3=p26b-c7-xml2-r39-s2a" \
    --featured p26b --cue-model p26b --batch 16
#    -> candle_demo/responses.jsonl (canned) + responses.validation.jsonl (the generations behind the rates)
#    The cue set (bands alone vs bands + LIBS lines, every trained species) for one model:
#    --cue-model in the run above (about a minute on a 3090), or merge it into an existing file:
./.venv/bin/python candle_demo/precompute.py --cue-only --cue-model p26b --batch 16
# 2. The training story for "How it was trained" (root venv: it reads the scraper databank and the corpus manifests).
../../.venv/bin/python candle_demo/build_training_story.py
# 3. The in-browser engine (once per change to src/ or wasm/; needs `rustup target add wasm32-unknown-unknown`):
#    page/spectra.wasm, which the page build inlines. Skip it and the page builds without a Live demo engine.
candle_demo/wasm/build.sh
# 4. The page: static/index.html (served) and spectra-demo.html (to share).
python3 candle_demo/build_page.py
# 5. The page's prompt builders and scorers vs the Python probes.
node candle_demo/test_probe_lib.js
```

- `build_page.py` needs only the Python standard library. On Windows it runs as `py candle_demo\build_page.py`.
- The fonts are downloaded once into `page/fonts/` (IBM Plex Sans and Mono, latin subset), so later builds are offline. Without them, the page uses the system fonts. `--no-fonts` skips them.
- `build_page.py` fails if the page would load anything over the network.
- Without `training_story.json`, `build_page.py` still builds; the page then hides the **How it was trained** tab.
- `precompute.py --limit 2 --device cpu --model "base=OLMo 2 1B base=base"` is a quick check on CPU (float32). With `--limit`, it writes `responses.debug.jsonl`.
- `make_bootstrap_jsonl.py` was the stopgap before precompute.py existed (the bf16 references and Q8_0 recordings of `v3l` / `base` stored in the 2026-09 probe files); the rebuilt probe files carry neither, so it only works on those files from git history.
- **The spectrum → name pairs are in the sample syntax** (`build_probes.record_text`, since 2026-10-27): bands → name is `corpus_xml2`'s lookup row (`<sample>\n<phase>` + the group, the six strongest canonical bands position-sorted with their intensities, + `<species>`; stop `</species>`), bands + lines → name and the cue set's `raman>name` are the chain (`probe_xml2.prompt_for`: the observed blocks, then the model writes the phase and closes the sample; `max_new` 256, stop `</sample>`). Each species entry carries `bands_rel` ([[cm⁻¹, intensity 1–100], …]) so the page rebuilds the blocks byte for byte. p26b on the T-60: the lookup 57 / 60 against 59 in the record form; the chain with the LIBS block 59 / 60, from the Raman block alone 42 / 60 (PROCEDURE §26b "the spectrum → name pairs in the sample syntax"). name → bands keeps the record form (the model writes no spectrum from a name in the sample syntax: 0 / 60). The sample tabs' phase lines carry each band's intensity (`corpus_xml2.GROUP_REL`, as p26b's corpora were built).
- **The probe files are built from the demo's record file** (`demo_scoring.DEMO_RECORDS`: p23f's §23f records, `--records` on every script). Since 2026-10-27 that gives the current formula spelling (Fe2O3, not Fe3+2O3), the LIBS lines in §23f's **measured form** (every element's lines at 10,000 K, unlabeled, in wavelength order with their relative intensities: the form the model trained on; the four-line block before that cost p26 44 species on the cue set), **64 new tokens for name → formula** (24 cut the long formulas), and **no laser in name → bands** (the record's `laser_nm` is a stretch for a natural query; the stripped records' `resolution_cm1="1"` header stands in its place, and p26b scores the same with either, while a bare `<raman>` loses three of 60 and drifts to the sample schema twice). `validation.json` is otherwise byte-identical to the research T-60 file (`bench/notation/validation_respelled.json`, which keeps 24 and the laser). precompute.py judges name → formula against the formula the probe file carries (`demo_scoring.probe_gold`), as the page's JS scorer always did; before 2026-10-27 it read the v6 record file and marked a model's exact v7 formula NEAR (PROCEDURE §23d, §26a), so an older responses file understates that pair.

The other pieces:

```sh
cd dev/rock_olmo
./.venv/bin/python candle_demo/build_probes.py            # probes.json + validation.json from --records (CPU; --reference adds the 2026-09 bf16 references, GPU)
./.venv/bin/python candle_demo/build_cue_probes.py        # cue_probes.json: 1666 trained species x 2 cues, the measured LIBS form (no GPU)
./.venv/bin/python candle_demo/build_sample_probes.py     # sample_probes.json: §26's samples (singles, impurities, LIBS-only, mixtures, paper samples) and their chain + forced-group probes (no GPU)
cd candle_demo
./target/release/spectra-demo quantize --src ~/models/rock-olmo/p22l-c6-xml1-r16-s2 \
    --out ~/models/spectra-demo/olmo2-1b-v3l-q8_0.gguf --dtype q8_0
./target/release/spectra-demo check-tokens --model ~/models/spectra-demo/olmo2-1b-v3l-q8_0.gguf --probes probes.json
./target/release/spectra-demo run --model ~/models/spectra-demo/olmo2-1b-v3l-q8_0.gguf \
    --probes validation.json --out /tmp/v.json
cd .. && ./.venv/bin/python candle_demo/check_quant.py --probes candle_demo/validation.json --run /tmp/v.json --model p26b \
    --responses candle_demo/responses.validation.jsonl   # the bf16 reference is precompute's file (the probe files store none)
# --probes candle_demo/probes.json ... --record stores a run in probes.json (make_bootstrap_jsonl.py --recorded reads it)
```

## Files

| path | what |
|---|---|
| `spectra-demo.html` | the built page to share (same as `static/index.html`) |
| `static/index.html` | the built page the server serves |
| `page/template.html`, `page/probe_lib.js` | the page source |
| `page/fonts/` | cached IBM Plex woff2 files and their manifest |
| `probes.json` | the 50 canned probes (10 species × 5 pairs), built from the demo's record file; the spectrum → name pairs in the sample syntax, the LIBS block in the measured form |
| `validation.json` | the 180 rate probes (60 species × 3 pairs); bands → name is the lookup; name → formula gets 64 new tokens |
| `cue_probes.json` | the cue set: every trained species, the chain from the Raman block alone and from the Raman + LIBS blocks (the measured form; each species carries its bands with intensities and its peaks) |
| `sample_probes.json` | §26's samples for the two sample tabs: each with its observed blocks, its gold phases (species, elements, the bands each owns) and the chain and forced-group prompts |
| `responses.jsonl` | the precomputed responses the page inlines |
| `training_story.json` | the corpus numbers, the stages and their training examples for **How it was trained** |
| `build_page.py`, `precompute.py`, `make_bootstrap_jsonl.py` | build the page and its responses |
| `build_training_story.py` | builds `training_story.json` from the scraper databank and the corpus manifests |
| `build_probes.py`, `build_cue_probes.py`, `build_sample_probes.py`, `check_quant.py`, `test_probe_lib.js` | build and check the probes |
| `src/` | the candle server: `quantize`, `serve`, `run`, `check-tokens`; `qolmo2.rs` + `qnn.rs` are the model, shared with the wasm build |
| `wasm/` | the in-browser engine: `src/lib.rs` (a plain C ABI over the same model), `build.sh` (vendors and patches candle-core for wasm32, builds `page/spectra.wasm`) |
| `page/spectra.wasm`, `page/wasm_engine.js` | the built engine and its JavaScript side (a worker), inlined into the page |

## Model names

The keys are the page's short names; the registry names (`dev/rock_olmo/MODELS.md`) are in the responses file's `source` and in the training story's model chips.

| key | registry name | what |
|---|---|---|
| `base` | OLMo-2-0425-1B | the base model |
| `p23s1` | `p23-c7-xml1-r17-s1` | stage 1, the domain pile |
| `p26b` | `p26b-c7-xml2-r39-s2a` | featured since 2026-10-27: §26b's sample model (the page's stage 3; the registry counts it as a second stage-2 pass) |
| `p23s2` | `p23c-c7-xml1-r18-s2a` | featured 2026-10-20 – 10-27 |
| `v3l` | `p22l-c6-xml1-r16-s2` | featured until 2026-10-20: §22l, corpus c6, XML system 1 (the single-mineral record) |

The GGUF files exist under both names; the registry names are symlinks to the originals.

## Speed (per probe, v3l)

| where | prefill + answer |
|---|---|
| i9-13900KF, CPU, Q8_0 | ~2 s (the base model runs to its 24-token cap, ~3 s) |
| RTX 3090, CUDA, Q8_0 | ~0.07 s |

On CPU, candle's quantized matmul reads the whole weight matrix once per prompt token. So prefill (~40–70 tokens) costs more than the answer does.

## Why Q8_0, not Q6_K

Measured on the §22l T group: 60 trained species, PSM, the demo's three pairs, HITs out of 60.

| build | bands → name | name → formula | name → bands |
|---|---|---|---|
| HF bf16 (the published probes) | 54 | 46 | 58 |
| candle f32 (unquantized, same runtime) | 54 | 46 | 58 |
| candle Q8_0, CPU | 53 | 45 | 58 |
| candle Q8_0, CUDA | 54 | 46 | 57 |
| candle Q6_K, CPU | 53 | 40 | 51 |

- The runtime is exact: f32 matches bf16 on all 180 verdicts.
- Q6_K loses 6–7 points on the forward numeric recall.
- On the canned set, Q8_0 and Q6_K give the same verdicts as bf16.
- The Q6_K files (1.2 GB each) are in `~/models/spectra-demo/` if RAM is tight.

## The part-3 talk (`talk/`)

A reveal.js deck (the part-2 deck's style) with the fresh assign chain live in the page: two Hematite + Quartz mixtures (90/10, 50/50), one slide a step (read, name, claim, subtract, name, claim, stop), the prompt pretty-printed with an arrow to the model's answer, one button running both mixtures in turn.

```
./.venv/bin/python candle_demo/talk/rehearse.py --out ~/tmp/demo_r61/trace_r61_Hematite_Quartz.json   # needs spectra-demo serve on :8090
./.venv/bin/python candle_demo/talk/build_talk_data.py --trace ~/tmp/demo_r61/trace_r61_Hematite_Quartz.json
node candle_demo/talk/test_talk_chain.js        # the page's chain rebuilds every rehearsal prompt byte for byte
python3 candle_demo/talk/build_talk.py          # -> ~/Downloads/rockOLMo_pt3/rockOLMo_pt3.html + models/ links
cd ~/Downloads/rockOLMo_pt3 && python3 -m http.server 8000   # then http://localhost:8000/ ; or open the file and pick the .gguf
```

In the browser (WebAssembly, one thread, Q8_0) every prompt token costs ~104 ms to read and every answer token ~135 ms, whatever the probe (bench 2026-11-17, headless Chromium on the i9: the earlier demo's probes ran 18–110 tokens, 2–11 s; its bands + lines probe 336 tokens, 36 s; the chain's prompts 230–283 tokens, 24–30 s). The engine keeps a prefix cache (six slots of keys and values; a prompt sharing a prefix with an earlier one reads only the tokens after it), so the claim and stop steps, which ask the name step's block again, cost a few seconds: the seven steps for both mixtures take 169 s (318 s without the cache), every answer identical to the CUDA rehearsal. Serving the folder with `spectra-demo serve --static ~/Downloads/rockOLMo_pt3 --model r61=<gguf>` adds a "model server" choice on the set-up slide. Each step slide also has "recorded", which fills in the rehearsal's answers.
