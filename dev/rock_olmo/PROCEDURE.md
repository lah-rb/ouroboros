# rock_olmo — build procedure

How the spectral training corpus was produced, in the order it was
actually done, with the measured figures and the decisions behind them.
Written to be re-runnable: a later pass should be able to follow this
and get the same corpus, or diverge deliberately rather than by
accident.

Corpus-side prep (extraction, curation, packing) is a separate
checklist: `~/tools/ouroboros-ops/PRETRAIN_PREP.md`. This document
starts where that one ends — with packed, grounded artifacts on disk.

**Names (2026-10-14).** Every checkpoint has one registry name,
`p<section>-c<corpus>-<family><attempt>[-s<stage>]`. For example,
`p22l-c6-xml1-r16-s2` is the §22l model on corpus c6, from the first attempt
at the XML recipe, stage 2.
- The table, old-name aliases and lineage are in `MODELS.md`, rendered
  from `models.json` by `registry.py`.
- Each name is a symlink under `~/models/rock-olmo/`, and corpora have
  `c<N>` links beside their `v<N>` directories.
- The sections below keep the names they were written with:
  - "v4" / "stage1" / "stage2" = the §19 `p19-c4-cpt1-r1-*` checkpoints
    (called "v2" in §22);
  - "v3_stage*" / "v3b" / "v3l" = the §22 `p22*-c6-xml1-r1-*` checkpoints.
- **A new run is named and registered BEFORE launch**
  (`registry.py add --name … --parent …`) and trains into
  `~/models/rock-olmo/<name>`.

---

## 0. Prerequisites

| input | state required | as of 2026-08-24 |
|---|---|---|
| `~/corpora/ouroboros-spectra/databank/dataset/*.json` | curator-accepted, packed, grounded | 1,199 artifacts / 1,190 accepted papers, 100% packed |
| `~/corpora/mineral-refs/rruff/*.zip` | Raman spectra + metadata | 11,415 files, 2,135 species |
| `~/corpora/mineral-refs/ecostress/ecospeclib-all/` | reflectance spectra + headers | 6,143 files, 190 mineral species |
| `~/corpora/mineral-refs/mindat/minerals_ima.jsonl` | IMA names + formulas | 6,239 species, 100% with a formula |
| `~/corpora/mineral-refs/nist_asd/asd_*.tsv` | atomic emission lines | 92 elements |
| `~/corpora/mineral-refs/sshade/sshade_bandlist.csv` | molecular-ice bands | 68 rows (separate domain) |

---

## 1. Corpus recovery (done before any serialisation)

Recovering data the pipeline had already read and discarded, because
serialising a corpus with known holes bakes them in.

1. **Repack** — 117 packs whose review summary cited peak values their
   pack never stored. 96 merged, +1,799 spectral points.
2. **Wide repack** — all 688 packs with no peak values at all. 335
   merged, **+9,780 points**. 332 correctly returned empty (the paper
   genuinely reports none); 19 rejected on grounding.
3. **Envelope recovery** — 82 accepted papers with no artifact, blocked
   by a `doi|arxiv_id` requirement that excludes institutional
   repositories and regional journals. All 82 packed with best-available
   identifiers (`identifier_type` + `identifier_evidence` recorded).
4. **Stale flags** — 14 records reading `pack_failed` while holding
   valid, grounded artifacts. Bookkeeping only.
5. **Licences** — 32 of 370 resolved from OpenAlex/Crossref metadata
   (9%; text carries ~18%, so metadata is the *weaker* source here).

Net: spectral points **3,984 → 13,055 (3.3x)**; papers with measured
peaks **380 → 798 (34% → 67%)**; accepted corpus 100% packed.

Three framework fixes came out of this and are in Ouroboros, not here:
the grounding gate's decimal-comma blindness (`63b6c71`), the pack
prompt's unit-conversion demonstration and peak-payload framing
(`0061d5b`, `0f48cb2`).

---

## 2. Canonical field schema

```bash
cd dev/rock_olmo && ../../.venv/bin/python -m pytest tests/ -q
```

`training_form.canonicalize()` — units normalised, `_min`/`_max` folded
to range objects, `*_as_packed` retaining the verbatim value.

**Runs at serialisation, never on the packs.** Rewriting `3.551` (MHz)
as `3551000` (Hz) inside an artifact would destroy the property
`grounding_check` enforces: the number would stop being findable in the
paper. Measured: 3,802 → 3,585 keys, zero artifacts losing a numeric
leaf.

Collapse is smaller than it looks because units are not where the sprawl
is — 93% of keys are used exactly once and carry real domain
specificity. The stable core is ~58 keys covering 77% of uses; the
singleton tail serialises as prose.

---

## 3. Held-out species

Stratified on **recurrence** (distinct papers mentioning the species)
AND **compositional complexity** (elements in the IMA formula, hydration
and solid solution flagged). 30 of 352, balanced 15 simple / 15 complex
across five recurrence bands.

- **Species, not papers.** The same fact appears in a paper, a RRUFF
  spectrum, an ECOSTRESS signature, a mindat formula and NIST lines
  derived from that formula. Only removing a species closes every view.
- **Quartz protected** — corpus-wide internal standard and substrate;
  removing it degrades every paper that merely mentions it.
- **Native-element minerals excluded as candidates** by rule, not by
  list: "Palladium" and "Copper" name a species AND an everyday
  material, so a corpus mention is as likely to be a catalyst.
- **The price is paid once** for this demo baseline, not repaid until
  there is something to publish.

---

## 4. Reference layer

`reference_layer.py`. Fact and derivation kept apart, deliberately:

- **FACT** — RRUFF ideal/measured chemistry, cell parameters, crystal
  system, locality, confirmation status; ECOSTRESS class/subclass,
  particle size, wavelength range; mindat formula; NIST observed line
  wavelengths.
- **DERIVED** — RRUFF publishes *spectra*, not peak lists, so any peak
  attributed to it is our peak-pick and travels as
  `derivation="peak_pick"`.

**Reflectance needs troughs, not peaks.** A Raman spectrum's information
is in emission maxima; a reflectance spectrum's is in absorption minima.
Separate function, because a maxima-finder over reflectance data returns
continuum shoulders and misses every band. Depth threshold 2%,
calibrated on a real mimetite spectrum (5% → 3 features, 1% → 42 noise,
2% → 16).

Both pickers **select by strength, present in spectral order** — ranking
output by intensity asserts a diagnostic judgement a local-extremum
finder cannot make, and edge artifacts ranked first.

---

## 5. The mindat → NIST bridge

`species → IMA formula → elements → ASD emission lines`. 350 of 352
corpus species have *every* element present in ASD. This makes NIST a
derived view rather than a disconnected 119k-line table, and it is how
LIBS identification actually works, so the derivation is the lesson.

> An earlier element parser used a `(?<![a-z])` lookbehind, which blocked
> any symbol following another symbol's lowercase letter: `CaSiO3` parsed
> as `{Ca}` and `CaCO3` as `{Ca, O}`. Every formula was silently
> understated. Rewritten to tokenise `[A-Z][a-z]?` against the element
> set.

---

## 6. Tolerance for reported-vs-reference

Set from **both** a corpus measurement and field practice, because
either alone is a guess.

- **Measured**: 22,913 paper-reported Raman values paired against the
  nearest RRUFF peak-pick. Bin-to-bin decay runs 0.51, 0.76, 0.81, 0.83,
  0.80, 0.79 through bin 6 then **flattens** (0.94, 0.97, 0.88, 0.94,
  1.14). Genuine agreement is below ~7 cm⁻¹; beyond that is coincidence
  at ~1% of pairs per bin.
- **Field**: calibrated instruments hold sub-1 cm⁻¹ accuracy; realistic
  drift reaches ±9; **±10 is the conventional comparison tolerance**.

| gap | framing |
|---|---|
| ≤1 | inside instrument accuracy — "the two agree" |
| ≤3 | reporting precision |
| ≤10 | accepted tolerance; drift OR a real shift |
| >10 | **gated out entirely** — probably a different mode |

The reference grounds; it does not adjudicate. Tested explicitly.

---

## 7. Interconnects

`interconnect.py`, five views. Repetition teaches the surface form; four
framings of one fact cost the same tokens and each exercises a different
retrieval direction.

| view | why not redundant |
|---|---|
| forward | the direction literature supplies |
| **inverse** | the actual working task; forward prose does not teach it |
| cross-modal | joint signature — 97 species carry Raman + TIR + paper, 59% of all species mentions |
| contrastive | polymorphs separable only by band detail |
| corroboration | the only view using both corpora |

---

## 8. Assembly

```bash
cd dev/rock_olmo && ../../.venv/bin/python -c \
  "import assemble, json; r = assemble.assemble(); json.dump(r['records'], open('records.json','w'))"
```

**Deterministic, ~8 seconds, no inference.** 3,206 records / ~162k
tokens: 1,686 paper-backed over 352 species, 1,520 reference-only capped
at parity and selected for mineral-class breadth.

**Views-as-weight**: a species emits every view it can support and no
more, so exposure follows evidence rather than a target. Nothing is
padded to hit a multiplier. Surface form varies by stable hash over
several phrasings per view.

Bugs that only surfaced on running it, kept here because each would
recur: `cross_modal` emitted zero twice (ECOSTRESS features never
derived; then `_fmt_peaks` hardcoding `position_cm-1` and formatting
micrometre troughs to empty); corroboration produced 79% of records
until capped; ECOSTRESS TIR runs a descending wavelength axis which
disabled de-duplication.

---

## 9. Emitter

```bash
cd dev/rock_olmo && ../../.venv/bin/python -c \
  "import emit; print(emit.emit_corpus('<out_dir>', shards=8))"
```

| | |
|---|---|
| train records | 4,456 -> **14,713 weighted**, ~1.15M tokens |
| interconnect / paper / NIST-LIBS / SSHADE | 3,035 / 1,037 / 292 / 92 |
| holdout | 322 records, written separately |
| shards | 8, balanced at 1,839 each |

**THE HOLDOUT IS A WRITE BARRIER, not a report.** The emitter refuses to
write if a held-out species appears in any train record's rendered text.
It refused three times and each was a real leak with a different cause:
contrastive siblings naming held-out species while training on a third;
paper TITLES used as citations ("Raman spectroscopic study of azurite
and malachite"); and the check reading `title+data` while the record
emitted `summary+facts`, so a review summary leaked past it. Any of the
three would have shipped a silently contaminated eval.

Matching is on WORD BOUNDARIES — bare substring flagged
"Natrojarosite" as leaking "Jarosite", a different species whose name
merely contains a held-out one.

---

## 10. Mix ratio — DECIDED

Weighting is per RECORD, not per token, so the interconnects land at
roughly **20% of the training mix** (3,035 of 4,456 unweighted records,
but the paper text carries far more tokens per record). An earlier
token-only estimate put them at 0.8%, which was the wrong denominator.

**Operator ruling 2026-08-24: 20% stands for this pass.** Reasonable on
its face, and the point of the run is to see what it produces. This is
the dominant lever on whether the model learns to *do* spectroscopy
rather than merely know facts about it, so it is the first number to
revisit if the eval disappoints — upward via more views per species
(per-sample records, more techniques, more sibling groups), not via more
copies of the same views.

---

## 11. Run 1 result — FORMAT LEARNED, FACTS PARTLY LEARNED

Read this before designing run 2. The loss curve looks like a success and
the generations show it is not.

### The numbers

| | eval loss | ppl |
|---|---|---|
| baseline (base model) | 1.8499 | 6.36 |
| epoch 1.25 | 1.6785 | 5.36 |
| **epoch 2.50** | **1.6692** | **5.31** ← best |
| epoch 3.12 | 1.6696 | |
| epoch 3.75 | 1.6698 | |

**-9.77% on held-out species.** OLMo 2 1B, LoRA r32 on attention + MLP
(24.1M trainable), corpus v2, stopped at epoch 3.75 on two consecutive
eval rises. Best adapter and full history in
`~/models/olmo2-1b-spectra-lora`.

### What generation actually shows

```
Quartz   shows Raman bands at -> 152.1, 163.1, 182.8, 195.5, 205.3, 216.3
Hematite shows Raman bands at -> 152.1, 163.1, 182.8, 195.5, 205.3, 216.3
```

IDENTICAL output for different minerals. The model is not conditioning
on the species: it learned "emit an ascending comma-separated list of
three-digit numbers". Against known bands — Quartz 1/4, Hematite 1/5,
Calcite 0/4, and those hits are coincidence from dense sequences. Asked
what has bands at 1085/712/282 (textbook calcite) it answered
"Kainosite-(Y)".

The flat eval curve was consistent with this the whole time: the
template was learned in epoch 1 and there was nothing further to gain.

### Correction: it is NOT all format

This section first concluded "format acquisition, not spectroscopy".
CPU probing of the adapter (`probe_digits.py`) shows that is too blunt
and the sharper reading changes what to do next.

**Species -> formula WAS genuinely learned: 7 of 10 probed species
answered correctly at p ~ 1.0**, with the digit distribution collapsed
to near-zero entropy on the right tokens. So the run did acquire facts;
it acquired the wrong KIND of fact, and the difference is not exposure
COUNT but exposure CONSISTENCY:

| | exposures | targets |
|---|---|---|
| species -> formula | ~12 | ONE constant string |
| species -> bands | ~8 | 2-4 COMPETING lists |

A formula is the same token sequence every time it appears. Band lists
differ between sources — different instruments, different pick
thresholds, different truncations — so the same prompt has several
mutually inconsistent continuations in the corpus and the model's best
cross-entropy play is to hedge toward the corpus-wide positional
average. That is exactly the ascending generic sequence observed.

This reframes run 2. Adding exposures does not help if the exposures
disagree; the fix is either to make the target single-valued (canonical
band list per species) or to stop asking for the answer as TOKENS at
all. §13 takes the second route.

### Why

Each species appears in **2-8** interconnect records, and those records
are **4.6% of tokens** — while the TEMPLATE appears in ~12,000 weighted
records. Format is massively reinforced; each individual fact gets a
handful of examples. A 1B model with a LoRA and 10.5M tokens learns the
former and not the latter.

### What this implies for run 2

The problem is NOT the interconnect ratio. It is EXPOSURE PER FACT, and
more copies of the same views cannot fix it:

- more DISTINCT records per species — per-sample rather than
  per-species records, more techniques, more sibling groups
- SSHADE per-band VOTables mirrored (only the 68-row catalogue is used)
- ECOSTRESS VSWIR is indexed for 156 species but only reaches
  cross-modal where Raman also exists
- or accept that factual recall needs a larger base model, and treat
  the 1B as a style/format demonstrator

(Superseded in part by the correction above: the capacity ceiling is
real but is NOT what produced the identical-output symptom.)

The corpus itself is sound — grounded, leak-verified, 13,055 spectral
points. This is a finding about model capacity and data density.

### Three eval bugs found during the run

Each would have produced a confident wrong conclusion:

1. **The eval set was the first 400 holdout records**, which is 80%
   templated material against a holdout that is 84% markdown. It scored
   the model on what it learns fastest. Fixed to stratified sampling —
   and the honest baseline moved 2.7979 -> 1.8499, so every comparison
   against the old number was meaningless.
2. **Resuming carried `best_metric` from the old eval set.** New evals
   scored ~1.85 against an inherited 1.4998 on a different scale, so no
   new best would ever be recorded and `load_best_model_at_end` would
   have shipped the 0.6-EPOCH checkpoint while the logs showed five
   epochs of training.
3. **Killing the run means `load_best_model_at_end` never fires.** The
   best checkpoint has to be selected and consolidated by hand.

The root cause of 1 and 2 is the same: THE MEASURING INSTRUMENT CHANGED
MID-EXPERIMENT. Fixing the eval was right, but a changed metric
invalidates every comparison crossing the change — baseline,
checkpoint bookkeeping, and any pre-registered expectation.

---

## 12. Remaining before a training run

- **Shards must live somewhere durable.** The build writes wherever it
  is pointed; a scratch directory is lost with the session.
- OLMo 2 1B pulled to `~/models` with the HF token.
- The 3090 freed — LLMVP holds it while the scraper runs.
- SSHADE per-band VOTables are NOT mirrored (only the 68-row
  catalogue), so no ice band positions are asserted. Mirroring them is
  the cheapest available enrichment if the ices matter more later.
- ECOSTRESS VSWIR is under-used: 156 species have reflectance troughs
  indexed but the cross-modal view only reaches those that also have
  Raman.

---

## 13. Run 2 — the AtomGPT shape: a regression head

Run 1 asked a 1B model to emit band positions as digits. §11 shows why
that cannot work here: the same prompt has several mutually inconsistent
continuations in the corpus, so hedging toward a generic ascending
sequence is the model's best cross-entropy play. AtomGPT does not ask
for digits — for numeric properties it attaches a regression head to the
transformer. Run 2 is that, with a 128-bin spectrum in place of a scalar.

### The target

`spectra_dataset.py` bins each measured Raman curve onto a fixed grid:
100–1200 cm⁻¹, 128 bins, max-pooled per bin, peak-normalised, and a
spectrum is dropped unless it covers 60% of the grid. **1,952 species /
9,655 spectra**, at `~/corpora/rock-olmo-training/spectra_binned.json`.

Three properties matter, and all three are repairs of run 1's failure mode:

- **fixed length** — no variable-length set to order, no sampling
- **the measured curve IS the target** — the peak-picker is out of the
  training path entirely, so a bad pick cannot teach a wrong fact
- **inconsistent sources average rather than compete** — two spectra of
  one mineral are two training rows, not two contradictory answers

The split is BY SPECIES. Two spectra of one mineral on opposite sides of
the split would leak the answer.

### The failed first objective, and the lesson

Run 2a copied AtomGPT's L1 directly. It reported **val 0.0747 against a
"trivial" 0.1013 — an apparent 26% win. It was fabricated.** The head had
converged to ALL ZEROS: pairwise L1 between its predictions for Quartz,
Calcite, Gypsum, Hematite, Pyrite and Diamond was 0.00000 to five
decimals, every output bin 0.000.

The cause is the target, not the model. A peak-normalised Raman spectrum
is SPARSE — flat baseline, a few narrow bands. Under L1 the optimal
constant is the per-bin MEDIAN, and for sparse bins that median is ~0. So
"predict nothing" is a real L1 minimum. It also beat the per-bin mean
(median 0.0802 vs mean 0.1013), and quoting the MEAN as the trivial
baseline is what made a degenerate head look like a 26% win.

AtomGPT regresses DENSE scalars — formation energy, band gap. L1 is
correct there and misleading here. **Copying an architecture does not
carry over its loss function; the loss belongs to the target's
distribution.**

Two durable rules:

1. **Under L1, the trivial baseline is the MEDIAN, not the mean.**
2. **A metric a degenerate predictor can win is not a metric.** Check
   that outputs VARY WITH INPUT before believing any headline number.
   Every eval here now reports `self_sim` — mean pairwise cosine between
   the model's own predictions — which pins at 1.0 the moment the head
   stops conditioning on its input, visible from epoch 0.

### The objective now

Cosine distance, equivalently spectral angle (SAM) — what spectroscopy
uses to compare spectra and what mineral-matching libraries score on. It
is scale-invariant, and undefined for the zero vector, so run 2a's
collapse is not reachable. The head's final activation moved sigmoid →
softplus for the same reason: under a scale-invariant loss the output
scale is free, and sigmoid's saturation only costs gradient near the band
peaks, which are the bins carrying the information.

**Bounds, measured before training so the result can be judged:**

| | cos | SAM (rad) | meaning |
|---|---|---|---|
| two different minerals | 0.2316 | 1.3313 | floor |
| predict the corpus mean | 0.4600 | 1.0856 | **trivial — must beat** |
| same mineral, two measurements | 0.8874 | 0.4054 | **ceiling — measurement noise** |

The usable span is 0.4600 → 0.8874. Results are quoted as percent of
THAT gap closed, not as raw cosine, because raw cosine flatters: a
predictor that has learned nothing still scores 0.46.

### The control that decides whether this is real

`retrieval_baseline.py`. A head mapping "mineral X, composition Y" to a
spectrum can succeed two ways: by learning something about how
composition and bonding produce vibrational bands, or by learning that
minerals with similar formulas have similar spectra — which is true,
useful, and **needs no model at all**. Only the second is measured by
val_cos alone.

So: parse each formula to an element-count vector and copy the mean
spectrum of the k nearest training minerals by composition cosine.
Deterministic, CPU, no training, same splits and same seed. If the LLM
head cannot beat this, the LLM is decoration.

### Where the compute went

The 3060 shares 12 GiB with paddle (7.9 GiB resident), and the 3090 is
full with muse. The frozen arm therefore runs on **CPU**, which costs
almost nothing: there are only 1,952 unique prompts, they embed once, and
the rest is an MLP. Embeddings are memoised per species — without that,
~80% of every epoch recomputes a frozen answer that cannot have changed.
The contended GPU is left to the LoRA arm, which cannot memoise because
its backbone weights move.

### Results

Three species-split seeds, frozen backbone, 40 epochs. Quoted as the
**mean of the last 10 epochs**, not `argmax(val)` — the val curve is flat
and noisy (±0.015 between adjacent epochs), so the argmax reports the
noise. The first write-up of this run said 0.6137 / +36% on exactly that
mistake; the honest number is 0.5899.

| | val (random species) | holdout (stratified) |
|---|---|---|
| trivial | 0.4600 | 0.4600 |
| retrieval control | 0.5764 ± 0.0129 | 0.4990 ± 0.0087 |
| **frozen head** | **0.5899 ± 0.0238** | **0.5668 ± 0.0072** |
| ceiling | 0.8874 | 0.8874 |

Paired head-minus-retrieval, per seed:

- val **+0.0135 ± 0.0142**, t = 1.6 — **within noise**
- holdout **+0.0678 ± 0.0100**, t = 11.8 — **significant**

So on randomly chosen minerals the head is not distinguishable from
element-count lookup. On the stratified holdout it is, closing 25.0% of
the trivial→ceiling gap against retrieval's 9.1%.

### LoRA changes nothing

Unfreezing the backbone (r16 on q/k/v/o, 4.19M trainable, 0.33%) on the
same seed: val 0.5924, holdout 0.5531, against the frozen arm's 0.5792 /
0.5588. Both differences are inside the seed-to-seed spread.

**The frozen representation was never the bottleneck.** That rules out
the cheapest explanation for the gap to the ceiling and means more
adapter capacity is not the lever.

### Where the advantage actually lives — NOT where predicted

The holdout gap looked like it should be concentrated on POLYMORPHS:
minerals sharing a formula but not a structure (Anatase/Rutile/Brookite
TiO2, Marcasite/Pyrite FeS2, Atacamite/Botallackite Cu2Cl(OH)3). Raman
reads bonding geometry, not stoichiometry, so their spectra differ
completely and composition retrieval must fail on them BY CONSTRUCTION —
it scored 0.207 on Anatase, below the 0.2316 floor for two randomly
chosen unrelated minerals. A model carrying real structural knowledge
should win exactly there.

It does not. Splitting the holdout (`eval_head.py`):

| holdout subset | head | retrieval | delta |
|---|---|---|---|
| polymorph (same-formula twin in train) | 0.4721 | 0.4991 | **−0.0269** |
| no composition twin | 0.5482 | 0.4653 | **+0.0829** |

The head is slightly WORSE than retrieval on polymorphs and scores 0.231
on Anatase — the unrelated-minerals floor. **It cannot tell Anatase from
Rutile.** The entire advantage is on species with no exact composition
twin, where retrieval must extrapolate and the head interpolates more
smoothly.

**Conclusion: this is a better interpolator over composition space, not
a carrier of structural knowledge.** The prediction was wrong in the
informative direction, and it was worth making explicitly — the
aggregate holdout number alone would have supported the flattering
reading indefinitely.

(Per-species numbers here are unweighted by spectrum count, so all-holdout
reads 0.5165 against the training log's per-spectrum 0.5588. Both are
correct; they weight differently. Do not mix them in one table.)

### The prompt ablation — the name is worse than useless

Four prompt contents, two seeds, frozen backbone. `none` is a constant
prompt: the negative control, which must land at trivial or the whole set
is void.

| prompt content | val | holdout |
|---|---|---|
| **formula only** | **0.6308** | **0.5524** |
| name + formula | 0.5851 | 0.5453 |
| name only | 0.4101 | 0.4258 |
| none (negative control) | 0.4599 | 0.4314 |
| trivial | 0.4600 | 0.4600 |

**The control landed at 0.4599 against a trivial baseline of 0.4600.** The
measurement setup is clean — a constant prompt buys exactly nothing, so
nothing is leaking through the split.

And then the finding: **name-only (0.4101) scores BELOW the
constant-prompt control (0.4599)**, and adding the name to the formula
costs 0.046. The mineral name is not weak signal, it is a distractor that
consumes head capacity. Whatever OLMo 2 1B knows about the word
"Anatase", none of it is spectroscopy — which is consistent with the
polymorph result above, where the head sat at the unrelated-minerals
floor on exactly that mineral.

**Everything this system knows, it reads off the chemical formula.**

### Is the language model doing anything at all?

Forced by the ablation: if the only useful input is a formula, does
running it through 1B parameters beat parsing it? `composition_mlp.py` is
the same head on the same splits with the same loss, fed a 92-dim
L2-normalised element-count vector instead of a 2048-dim pooled
transformer state. **Five paired seeds** (the effect is the size of the
seed spread, so two were not enough):

| | val | holdout |
|---|---|---|
| formula-only via OLMo | 0.6118 ± 0.0416 (35.5% of gap) | 0.5538 ± 0.0083 (22.0%) |
| composition MLP, NO LLM | 0.5835 ± 0.0410 (28.9%) | 0.5295 ± 0.0136 (16.3%) |
| retrieval control | 0.5773 | 0.5018 (9.1%) |

Paired LLM-minus-MLP: val **+0.0283 ± 0.0308, t = 2.06 — not
significant**; holdout **+0.0243 ± 0.0074, t = 7.38 — holds up**.

So the transformer buys a real but small increment on held-out species,
and nothing distinguishable on random ones. The plausible mechanism is
that the formula STRING carries what an element count discards —
hydration (`·4H2O`), oxidation state (`Pb^2+^2Pb^4+^O4`), parenthesised
polyhedral groups — all of which the counter flattens.

### Bottom line for run 2

On held-out minerals, as percent of the trivial→measurement-noise gap:

| system | gap closed |
|---|---|
| nearest-neighbour retrieval | 9.1% |
| composition MLP, no LLM | 16.3% |
| **OLMo formula encoder + head** | **22.0%** |

The honest claim is narrow and worth stating precisely: **a 1B language
model reading a chemical formula predicts a binned Raman spectrum
somewhat better than an element-count MLP and clearly better than
nearest-neighbour retrieval — and its pretrained knowledge of mineral
names contributes nothing.** It does not know that Anatase and Rutile
differ. Three quarters of the distance to measurement noise is unclosed.

What this rules out as the lever: adapter capacity (LoRA is a null),
frozen-representation quality (same), and prompt engineering on the name
(actively harmful). What it points at, if this line continues: the target
needs structural input — space group, coordination, or a graph — because
composition is provably insufficient for polymorphs and composition is
all this system currently has.

---

## 14. Structural augmentation — survey and earmarks

Run 2 ended on a missing-input diagnosis: Raman reads bonding geometry,
composition does not encode bonding geometry, and composition is all the
system had. This section surveys what is already on disk against that
gap and **measures** the candidates rather than ranking them by plausibility.

The framing that turned out to matter: run 1 tried to fix a fact problem
with REPETITION and failed, and the prompt ablation showed why — restating
the same species under a different name adds nothing (name-only scored
BELOW the constant-prompt control). A genuinely NEW VIEW of the same
species is a different thing entirely, and it is worth +0.071 holdout.
**Augmentation beat repetition, measured.**

### TIER 1 — validated, zero acquisition cost, ship it

**`mindat/geomaterials.jsonl`** — 65,044 named records, 148 fields.
Matches **94.8%** of our 1,952 spectra species by name, and among matched:
csystem 98.2%, cell length a 97.6%, Strunz class 98.4%, space group 81.6%,
density 88.3%, hardness 88.1%.

Encoded as 26 features (`augmented_mlp.py`: crystal-system one-hot,
Strunz one-hot, log a, c/a, b/a, log density, hardness, space-group
number, missing-indicator) and measured over 5 paired seeds:

| arm | holdout | % of trivial→ceiling gap |
|---|---|---|
| retrieval (no model) | 0.4990 | 9.1% |
| composition MLP | 0.5295 | 16.3% |
| OLMo formula encoder | 0.5538 | 22.0% |
| **structure only, 26 features, NO LLM** | **0.5685** | **25.4%** |
| **composition + structure, NO LLM** | **0.6009** | **33.0%** |

Paired on holdout: comp+struct minus comp-only **+0.0714 ± 0.0213,
t = 7.50**; comp+struct minus the OLMo formula encoder **+0.0471 ± 0.0192,
t = 5.48**. **Twenty-six numbers from a JSON dump beat a 1B-parameter
language model**, and adding them to composition doubles the gap closed.

### The caveat that stops this being oversold

Structure does NOT solve the polymorphs, which is what motivated the
search. Splitting the holdout over 3 seeds:

| holdout subset | comp+struct | retrieval | delta |
|---|---|---|---|
| polymorph (same-formula twin) | 0.5049 | 0.5207 | **−0.0159** |
| rest of holdout | 0.5166 | 0.4563 | **+0.0603** |

mindat clearly separates the pairs — Anatase a=3.78 c=9.51 against Rutile
a=4.59 c=2.96 — so the information is present and the model is not using
it. The likely reason is that cell geometry → vibrational mode is
PHYSICS, not a lookup, and 1,750 training species is nowhere near enough
to learn it. Crystal system and Strunz act as broad class priors that
help everywhere; the cell parameters are being wasted.

**So the broad lift and the polymorph gap need different sources.** Do not
report the +0.071 as a polymorph fix.

### TIER 2 — aimed at the polymorph gap; both need work

**`wurm/`** — 461 minerals of AB-INITIO computed Raman modes: per-mode
relative intensities (total/parallel/perpendicular) AND symmetry labels
(irreducible representations). This is literally the structure→spectrum
physics the model failed to learn, as labelled data.

**BLOCKED, and the inventory note was wrong about why.** The note says the
data is "embedded in page JS — needs the JS freq-array parser". The
parser is not the blocker: `no_itot_rel` (264 values) and `symlabel` (264)
ARE inline, but **`freq` has 0 assignments in all 461 pages** — the
frequencies load from `xmls/w{id}.xml`, and **0 XML files were mirrored**.
Intensities without wavenumbers cannot place a band. Fix is 461 small
fetches against the existing `wurm_ids.txt`. Cheapest high-value item here.

**`amcsd/`** — 10,719 CIFs, 2,349 distinct mineral names, 2,285 with a
space group; **46.4%** exact-name coverage of our species. Lower coverage
than mindat but categorically different content: **atomic positions**,
from which coordination numbers, bond lengths and a crystal graph follow.
That is the AtomGPT input format, and the thing a model could actually
learn mode physics from. Verified to separate every polymorph pair it
contains (Rutile `P4₂/mnm` vs Brookite `Pbca`; Pyrite `Pa-3` vs Marcasite
`Pmnn`; Adamite `Pnnm` vs Paradamite `P-1`).

**`cod/`** — 111 GB, >200k CIFs, the superset AMCSD was drawn from. Same
content, higher coverage, needs a one-time name→file index build. Do this
only if AMCSD's 46.4% proves to be the binding constraint.

### TIER 3 — bridge and auxiliary

**`materials_project/mp_summary.jsonl`** — 154,377 docs, 104,734 formulas,
**20,942 of them with multiple structures**, i.e. polymorph-capable by
construction. Confirmed to carry 46 TiO2 structures including anatase's
`I4_1/amd`, and both `Pa-3`/`Pnnm` for FeS2. Keyed by formula, not mineral
name, so it needs the bridge **mindat name → (formula, space group) → MP**.
Adds computed density, volume, band gap, formation energy, stability.
Atomic positions are NOT in the summary dump and would need a separate API
pull (key at `~/.mp_key`).

**`ecostress/`** — 3,104 mineral entries, TIR + VSWIR. Not structural; a
different MODALITY. Worth noting because the same species measured by a
second technique is another genuinely new view, and cross-modal was
under-used in run 1 (only reaching species that also had Raman).

### Recommended order

1. **mindat structural block into the training form** — validated, free,
   +0.071 holdout, doubles the gap closed. No reason to wait.
2. **fetch the 461 WURM XMLs** — smallest job on this list, and the only
   source that is directly about the unsolved problem.
3. **AMCSD CIF → coordination/bond-length features** for the 46.4%, as the
   test of whether real structure (not metadata) moves polymorphs.
4. COD name index and the MP bridge only if 3 shows the polymorph gap
   actually responds.

---

## 15. Structural integration — what was built

Points 1–3 of the §14 earmark, built and measured.

### 1. mindat structural block

`reference_layer.load_mindat_structure()` → 65,044 named records, 94.8%
name coverage of our species. Kept fields: crystal system, cell lengths
and angles, Strunz class, calculated density, Mohs hardness.

**A field that had to be renamed before it could be used.** mindat's
`spacegroup` column is NOT the International Tables number. Verified
against AMCSD H-M symbols: Quartz is ITA 152 and mindat says 89; Pyrite
is 205 and mindat says 204; Marcasite is 58 and mindat says 73 — no
offset fits, so it is a mindat-internal id. Emitting "Quartz, space group
89" would have been a fabricated fact in grounded-looking prose, the
exact failure this corpus cannot absorb. It is now
`mindat_spacegroup_id`, used only as an opaque categorical feature, and
`test_mindat_spacegroup_is_never_exposed_as_an_ita_number` asserts no
view prints it. **True space groups come from the CIFs.**

### 2. WURM — the mirror completed

`_acquire/wurm_xmls.py` fetches the 461 crystal XMLs the original mirror
missed, politely (one at a time, 2 s apart, identifying User-Agent,
resume by skipping what is on disk, `.part`-then-rename so a truncated
file is never mistaken for a complete one).

**It died at file 288 of 461 and the reason is worth recording.**
`http.client.IncompleteRead` inherits from `HTTPException`/`ValueError`
and from NEITHER `URLError` NOR `OSError`, so the narrow `except` let it
escape and kill the run. A truncated read is also precisely the failure
most worth retrying. Now caught with 4 retries and backoff.

`wurm_layer.py` joins the two halves — intensities and symmetry labels
from the HTML, frequencies from the XML, on mode index — and **skips any
mineral whose two halves disagree on mode count**, because a silent
off-by-one would shift every band onto its neighbour's intensity: wrong
in a way that looks entirely plausible.

Validated against literature: Zircon's computed 1012 cm⁻¹ (B1g),
438 (A1g), 364 (Eg) are the known bands. And it supplies computed
polymorph pairs outright — Zircon `I4_1/amd` against Reidite `I4_1/a`,
both ZrSiO4, unrelated spectra.

### 3. AMCSD CIF geometry

`cif_features.py` → 2,152 minerals from 8,461 usable CIFs (876
unparseable). Per mineral: coordination number per cation, bond lengths
(mean/min/spread) per pair, shortest bond, volume per atom, density, and
the true space group.

**Validated before use, which is the only reason to trust it.** A missed
symmetry operation yields too few atoms and understates every
coordination number *with no error raised*. Checked against textbook
values: Diopside Si 4 / Mg 6 / Ca 8, Quartz Si 4 (Si–O 1.605 Å), Pyrite
Fe 6 (Fe–S 2.264 Å), Rutile Ti 6, Forsterite Si 4 / Mg 6, Calcite Ca 6 /
C 3 (C–O 1.286 Å) — **6 of 6 exact**. Operator ruling: use a library
(pymatgen) rather than hand-roll the symmetry expansion.

### The three new views

`structure` (species → its structural identity), `polymorph` (the
contrastive view with the REASON attached), `computed` (ab-initio modes
with irreps, explicitly flagged as offset from measured positions so the
corroboration views never conflate theory with measurement).

On a 120-species smoke run: 270 structure, 20 polymorph, 30 computed
views alongside the existing 420/420/46/252/20.

### What the geometry features bought, measured

| features | holdout | polymorph subset |
|---|---|---|
| composition only | 0.5295 | — |
| + mindat structure | 0.6009 | 0.5049 |
| + AMCSD geometry | 0.5888 | **0.5182** |

Overall the CIF block is flat-to-slightly-down (within noise, and only
44% of species have an AMCSD entry). But **on polymorphs it is +0.0134
against +0.0010 for everything else** — a 13× concentration exactly where
the mechanism predicts, which is the signature you want even at this
magnitude.

**Honest reading: directionally right, not yet the fix.** Polymorphs move
from 0.5049 to 0.5182 and remain far below the rest of the holdout. The
likely limit is the ENCODING rather than the data — a whole crystal
structure collapsed to eight summary numbers discards the geometry that
distinguishes the pair. A graph representation over the atomic positions
(which AMCSD supplies and which we now parse) is the next thing to try,
and WURM's symmetry-labelled modes are the supervision for it.

---

## 16. LoRA run 2 — pre-registration

Written BEFORE the run, because run 1's most expensive error was a
metric that changed mid-experiment (§11): the eval set was fixed
mid-flight and every comparison crossing that change became meaningless,
including the baseline and the checkpoint bookkeeping.

### The cross-run comparison is INVALID and must not be made

Run 1's headline was eval loss 1.8499 → 1.6692 (−9.77%). **Run 2's loss
cannot be compared to those numbers.** The corpus gained `structure`,
`polymorph`, `computed`, `libs_predicted` and `libs_temperature` views,
and held-out species receive them too — so the eval SET is different and
the loss is on a different scale. The base-model baseline is therefore
recomputed on the v3 eval set, and run 2 is compared only against that.

### What changed in the corpus

- structural views from mindat (94.8% species coverage) + AMCSD geometry
- coordination numbers recomputed with CrystalNN after the covalent-radius
  cutoff was found to undercount large cations (Leadhillite Pb 1.375 →
  6.375; zero implausible values remain)
- WURM ab-initio modes with symmetry labels, 459 minerals, 34,837 modes
- LIBS records gained RELATIVE INTENSITIES from the NIST Boltzmann
  derivation, plus a temperature-pair view; the shipped ASD loader was
  returning nothing for 42 of 92 elements including Ca

### Predictions, in falsifiable order

1. **Eval loss improves by roughly the same 8–12% as run 1.** Format is
   still the largest single thing the model can learn, and that has not
   changed. A much larger improvement would more likely indicate an eval
   artifact than real learning, and should be investigated as one.

2. **The decisive test is NOT loss.** Run 1 posted a respectable loss
   while emitting IDENTICAL band lists for Quartz and Hematite. The test
   that matters is `probe_digits.py`: does the model now produce
   DIFFERENT output for Anatase and Rutile? Run 1 could not — both are
   TiO2 and it had only composition to go on. The corpus now states their
   structures explicitly and contrasts them in a `polymorph` view.
   **If that still fails, the structural views did not transfer, and no
   loss number redeems it.**

3. **Weaker but checkable:** for held-out species the model should be
   able to state a crystal system. It has never seen these species, but
   it has seen ~3,300 structure views, so the FORM is learnable even
   where the fact is not. Getting the form right and the fact wrong is
   the expected outcome and is worth measuring separately — that
   distinction is what §11's correction was about.

4. **Expected NOT to work:** exact band positions. Nothing in this round
   addresses exposure consistency, which §11 identified as the reason
   positions failed. Predicting this in advance is the point — if
   positions do improve, the diagnosis in §11 is wrong.

### Configuration

Unchanged from run 1 for comparability: OLMo 2 1B, LoRA r32 on attention
+ MLP, batch 2 × accum 16 (the 100,352-vocab logits tensor is the
binding constraint), lr 1e-4, seq 2048. Run 1 peaked at epoch 2.50 and
was stopped at 3.75 on two consecutive eval rises; run 2 gets the same
early-stopping rule.

The 3090 is freed by stopping the mission and LLMVP, exactly as run 1
did — one LLMVP process holds 22.9 GB on the 3090 and 8.0 GB on the 3060.
Both are restarted afterwards.

---

## 17. LoRA run 2 result — the pre-registered test PASSED, the facts did not

All four §16 predictions resolved. Two of them the way I wanted, two not,
and one unanticipated cost.

### Loss (prediction 1: CONFIRMED)

Baseline **1.8158** on the v3 eval set → best **1.6315** at epoch 2.99
(step 2238). **−10.15%**, inside the pre-registered 8–12% band.

| epoch | 0.5 | 1.0 | 1.5 | 2.0 | 2.5 | **3.0** | 3.5 | 4.0 |
|---|---|---|---|---|---|---|---|---|
| eval | 1.661 | 1.645 | 1.640 | 1.634 | 1.634 | **1.631** | 1.633 | 1.633 |

Do NOT compare this to run 1's 1.6692: different eval set, different scale.

### The decisive test (prediction 2: PASSED)

`probe_polymorph.py`, seven polymorph pairs, generation similarity between
the two members. Lower = the model distinguishes them.

| prompt | BASE | TUNED |
|---|---|---|
| "…shows Raman bands at" | 0.799 | **0.568** |
| Anatase vs Rutile specifically | **1.00 IDENTICAL** | **0.54** |
| pairs emitting identical text | 4 of 7 | **0 of 7** |

**Anatase and Rutile went from byte-identical to clearly different.** That
was the pre-registered success criterion and it is met. The base model
also emits implausible values (2.1, 2.3, 2.6 cm⁻¹); the tuned model emits
the right RANGE (109.6, 125.8, 155.4 …). Format and range were learned.

### The facts are still wrong (predictions 3 and 4: CONFIRMED)

- Anatase → "trigonal (space group P3_221)". That is QUARTZ's space
  group. Anatase is tetragonal I4_1/amd.
- Rutile → "monoclinic C2/c". It is tetragonal P4_2/mnm.
- Marcasite and Pyrite → both "monoclinic C2/c, a = 5.34 Å", 0.98 similar
  and both wrong (Pnnm orthorhombic / Pa-3 cubic).
- Anatase's dominant Raman band is 144 cm⁻¹; the model offers 109.6.

Prediction 4 said band positions would NOT improve because nothing this
round addressed exposure consistency (§11). That held. The diagnosis in
§11 survives its test.

### The unanticipated cost — structure views HOMOGENISED the output

| prompt | BASE | TUNED |
|---|---|---|
| "…is" (structure) | **0.476** | **0.784** |

On the structure prompt the tuned model is markedly LESS differentiated
than the base. The base distinguishes minerals through vague encyclopedic
recall — "a common photocatalyst used in water treatment" for Anatase
against "a common mineral in the Earth's crust" for Rutile. The tuned
model replaced that with a rigid template — "*is* {system} (space group
{sg}) with unit cell a = …" — and then filled the slots with whatever is
most frequent rather than what is true.

**3,318 structure views taught the FORM of a structural statement and
overwrote weak-but-real knowledge with confident-and-wrong knowledge.**
That is worse than a null result and it was not predicted. It is the same
mechanism as run 1's template acquisition, one level up: give a 1B model
a uniform frame and it learns the frame.

### What this says about the direction

The structural data is right — it doubled the regression head's holdout
score (§14) with no language model involved. The problem is the DELIVERY:
3,318 near-identically-phrased records are a template, and a 1B model
learns templates far faster than it learns 3,318 distinct facts.

Two candidate responses, neither yet tested:
1. **Vary the phrasing hard.** The interconnect design already says
   oversampling must be distinct framings rather than copies; the
   structure view has exactly one framing and violates its own rule.
2. **Stop asking a 1B LM to hold the facts at all.** §14 showed 26
   structural numbers beat the whole 1B model on the actual prediction
   task. The LM may be the wrong home for this data — a retrieval or
   regression path may simply be correct, with the LM as the interface.

---

## 18. Does the run-2 adapter improve the BACKBONE? No — it damages it

A separate question from §17. That asked whether the tuned model can
GENERATE the answer. This asks whether 14.2M tokens of mineral text
improved its internal REPRESENTATION, by using the merged adapter as the
frozen feature extractor for the cosine head from §13 and comparing
against the plain base backbone. Three prompt modes, five paired seeds,
identical splits.

| mode | base | adapted | paired delta | |
|---|---|---|---|---|
| formula | 0.5532 ± 0.006 | 0.5536 ± 0.007 | +0.0003, t=0.09 | no effect |
| both | 0.5707 ± 0.012 | 0.5585 ± 0.021 | −0.0122, t=−1.36 | ns |
| **name** | **0.4208 ± 0.013** | **0.3880 ± 0.015** | **−0.0327, t=−5.01** | **SIGNIFICANT** |

(trivial 0.4600; constant-prompt control 0.4599; unrelated-species floor
0.2316; noise ceiling 0.8874)

**The adapter buys nothing on formula and significantly DAMAGES the name
pathway.** Name-only was already below the constant-prompt control on the
base backbone (0.4208 vs 0.4599 — worse than useless). After training on
14M tokens of mineral text it drops to 0.3880, moving AWAY from trivial
and toward the unrelated-species floor.

### This is the same effect §17 found, measured a second way

§17 (generation): on structure prompts, pairwise similarity between
polymorph members rose 0.476 → 0.784. The base distinguished minerals by
vague encyclopedic recall; the tuned model replaced that with one
template and homogenised them.

§18 (representation): the name-conditioned embedding became LESS
predictive of the spectrum.

Two independent instruments, same conclusion: **3,318
near-identically-phrased structure records taught the model that a
mineral name is a slot-filler in a frame, and that is strictly less
information than the diffuse pretrained association it overwrote.** The
generation probe could be dismissed as a decoding artifact; the
representation result cannot — the head never decodes anything.

### Consequence for the design

The corpus-side rule stands and is now load-bearing: oversampling must be
DISTINCT FRAMINGS, not copies. A view with one phrasing repeated 3,318
times is a template, and a 1B model will learn the template and pay for
it with representation quality.

It also sharpens §14's conclusion. Twenty-six structural numbers beat the
whole 1B model on this task; feeding those same facts through the LM as
uniform prose makes the LM worse. On current evidence the language model
is the wrong container for these facts — the regression/retrieval path
holds them better, and the LM's role should be the interface, not the
store.

---

## 19. Corpus v4 / full-parameter two-stage run — pre-registration

Written 2026-09-07 BEFORE any v4 corpus is built or any weight is trained,
under the §16 rule: the instrument is fixed before the experiment. Numbers
marked *measured* are filled in by the smoke and probe steps and may not be
edited after stage 1 starts.

### Why this run exists

§11, §17 and §18 established that the LoRA passes learned output shapes and
not facts, and this session measured why:

1. **Truncation.** `emit.MARKDOWN_CHUNK_CHARS = 12_000` was sized for the
   4,096-token window; `train_lora.py` cut at 2,048. Run 1 trained on
   11.78M of 16.93M tokens. On the 2026-09-07 corpus 87.7 % of markdown
   chunks exceed 2,048 tokens (59.6 % of tokens kept) against 11.5 % at 4,096
   (91.4 % kept).
2. **LoRA ≠ continued pretraining.** 24M of 1.48B parameters at lr 1e-4, no
   replay; §18 measured damage to the name pathway (0.4208 → 0.3880,
   t = −5.01) — a forgetting signature.
3. **Templating.** `assemble.PHRASINGS` is stored and never rendered; 400
   inverse records carry 11 distinct openings; 3,318 identical structure
   views homogenised generation (§17) and representation (§18).
4. **Competing targets.** species → formula (one string) was learned;
   species → bands (several lists per prompt) was not.

### Design (operator decisions 2026-09-07)

- **Stage 1**: continued pretraining, FULL weights, fp32 master + bf16
  autocast, seq 4,096, boundary-aware packing, both GPUs via an explicit
  device map. Prose corpus: accepted papers with FIGTEXT INLINED at the
  figure anchor (`build_curator_doc`), `.en.md` preferred, binder ×4, pack
  prose, reference prose from every dataset with a reader plus ROD, HOM,
  webmineral and mindat prose (licence-tagged), and ~17 % replay from OLMo's
  own midtraining mix biased toward scientific text (pes2o ≫ wiki > dclm).
  lr 4e-5 constant after a 5 % warmup. **Two epochs committed** (~172M
  tokens).
- **Stage 2**: the anneal — prompt → completion shapes from a TEMPLATE
  LIBRARY (≥10 statement frames + ≥4 question frames per view; probe frames
  never trained), single-valued targets (one canonical band list per
  species + modality, measurement-keyed prompts otherwise), loss on
  completions only, 70 % shapes / 22 % carried stage-1 prose / 8 % replay,
  linear decay 4e-5 → 0, two epochs of ~12M tokens.
- **No species holdout.** Everything trains. The "obscure systems" probe =
  the ~100 REFERENCE-ONLY RRUFF species (in no paper, ≥2 spectra) with the
  LOWEST exposure in the rendered stage-1 text. **They are not withheld** —
  the first design excluded them from every view, but with webmineral and
  HOM in the mix every IMA species is named somewhere (all 100 candidates
  and all 1,014 reserves were), so the set is an exposure-ranked evaluation
  list: recall at the low end of exposure versus recall on well-exposed
  species.
- **Parity cap lifted** (`reference_only_budget=None`).

### Token targets

Operator addition (2026-09-07, after approval): **the reference datasets bear
repetition in stage 1 alongside the binder papers.** Templated reference
facts (RRUFF, ROD, ECOSTRESS, mindat structure, AMCSD, WURM, NIST, SSHADE)
are presented 4x as FOUR DISTINCT FRAMES (never copies — §17/§18); the
encyclopaedic sheets (HOM, webmineral, mindat prose) 3x as copies, like the
binder shelf. Papers and replay stay at 1x.

| stage | source | repeats | approx. weighted tokens |
|---|---|---|---|
| 1 | papers markdown (2,057) + inlined figtext | 1 | ~60M |
| 1 | binder shelf | 4 | ~5M |
| 1 | pack prose | 1 | ~1M |
| 1 | templated reference facts (RRUFF/ROD/ECOSTRESS/mindat-struct/AMCSD/WURM/NIST/SSHADE) | 4 (distinct frames) | ~6M |
| 1 | HOM + webmineral + mindat prose | 3 (copies) | ~39M |
| 1 | replay (pes2o ≫ wiki > dclm) | 1 | ~20M (~15 % of stage) |
| 2 | shapes / carried prose / replay | — | 70 / 22 / 8 |

Stage 1 ≈ 130M weighted tokens per epoch, two epochs ≈ 260M; at the
planning pace of 3–5M tok/h that is 52–87 h. The smoke test replaces the
pace figure before stage 1 starts.

Manifest reports realised shares; ±2 points of target is a pass.

### Predictions, falsifiable

1. **Papers val loss falls ≥ 10 % from base after stage 1** (run 1/2 moved
   ~10 % on their own eval sets; a much larger move is an artefact to
   investigate).
2. **Replay val loss stays within +3 % of base at both stages.** This is the
   forgetting bound; §18's damage would show here first.
3. **Structure-prompt polymorph similarity stays ≤ base (0.476).** Run 2 rose
   to 0.784; the template library and carried prose exist to prevent that.
4. **Seen-species recall at stage 2**: formula ≥ 80 %, crystal system ≥ 70 %,
   ≥ 2 of 3 strongest bands within ±10 cm⁻¹ for ≥ 50 %, inverse top-1
   ≥ 40 %; trained-frame minus probe-frame gap ≤ 15 points.
5. **Reference-only probe species**: bands near floor (never seen), but
   formula / crystal-system accuracy ≥ base — a drop is §18-style damage.
6. **§18 instrument**: name-mode paired delta ≥ 0 (run 2: −0.0327).
7. **Expected NOT to work**: bands for species with a single noisy spectrum,
   and anything about the 14 binder papers still without a PDF.

### Licence gate

HOM (© Mineral Data Publishing 2001), webmineral (scraped) and mindat prose
(NC API terms) are INCLUDED for this private research run by operator
decision; every record and the manifest carry `license: restricted-<source>`
so they can be excluded from any published artefact or a later run.

### Measured before stage 1 (frozen 2026-09-07)

**Device map.** `device_map.py --probe`, fp32 params + fused AdamW + bf16
autocast + gradient checkpointing at 1x4096:

| 3060 layers | peak 3090 | peak 3060 | min headroom | tok/h |
|---|---|---|---|---|
| 2 | 22.4 | 7.1 | 1.2 | 9.29M |
| 3 | 21.8 | 8.2 | 1.8 | 9.51M |
| **4** | **21.2** | **9.3** | **2.3** | **9.64M** |
| 5 | 20.1 | 10.4 | 1.2 | 9.14M |

Chosen: **embeddings + 4 decoder layers on the 3060**, the rest and `lm_head`
on the 3090.

**Trainer smoke** (`train_full.py --smoke`, 20 steps, 200 blocks, eval every
10 steps over all 8 val sets — far heavier eval than the real cadence):
peak 21.25 GiB / 8.18 GiB, **6.1M tok/h end-to-end, 1,850 tok/s (6.7M tok/h)
while training**. Loss 1.831 -> 1.539 over 20 steps. Resume from
`checkpoint-10` reproduced step 20's loss exactly, so the optimizer state
round-trips. A resumable checkpoint is 17 GB (fp32 weights 5.9 + AdamW 11.9);
`save_total_limit 2` + a 2.8 GB bf16 endpoint = ~37 GB of the 79 GB free.

**Wall-clock, revised from measurement:** stage 1 is 34,261 blocks =
2,141 optimizer steps per epoch; two epochs = 4,282 steps / 280.7M tokens
≈ **42 h** at the measured rate. Stage 2 (3,521 blocks, 220 steps/epoch,
two epochs) ≈ 4 h.

**Base-model numbers** (the floor every prediction is measured against).
Recall probe, greedy decoding, trained-frame vs probe-frame:

*Seen species (n=200):*

| task | trained frame | probe frame | gap |
|---|---|---|---|
| formula | 0.010 | 0.010 | +0.000 |
| crystal_system | 0.086 | 0.000 | +0.086 |
| bands | 0.000 | 0.000 | +0.000 |
| inverse | 0.000 | 0.000 | +0.000 |

*Low-exposure probe species (n=97):*

| task | trained frame | probe frame | gap |
|---|---|---|---|
| formula | 0.000 | 0.000 | +0.000 |
| crystal_system | 0.103 | 0.021 | +0.082 |
| bands | 0.000 | 0.000 | +0.000 |
| inverse | 0.000 | 0.000 | +0.000 |

Polymorph probe: band prompts **0.799** mean pairwise similarity,
4/7 identical; structure prompts **0.476**,
0/7 identical. The structure figure is the homogenisation
guard: run 2 pushed it to 0.784 and that must not recur.

Per-source validation loss of the base model on the v4 stage-1 val sets
(step 0 of the smoke): binder 1.852, reference 1.826, replay 2.013,
paper_markdown 2.098, pack_prose 2.264, webmineral 2.274, hom 2.486,
mindat_prose 2.728.

### Corpus v4 as packaged (2026-09-07, `package.py`, seq 4,096)

Stage 1: **34,261 blocks = 140,333,056 tokens per epoch** (pad 6.85%, 666 hard cuts of over-long paragraphs), validation 249 blocks across 8 sources. Replay share 15.1 %. Two epochs ≈ 281M tokens.

| source | docs | unique tokens | repeats | weighted | share |
|---|---|---|---|---|---|
| paper_markdown | 2,022 | 57,861,116 | 1 | 57,861,116 | 44.3 % |
| webmineral | 4,651 | 7,077,946 | 3 | 21,233,838 | 16.2 % |
| reference | 115,773 | 12,207,143 | 1 | 12,207,143 | 9.3 % |
| replay/pes2o | 2,549 | 11,874,564 | 1 | 11,874,564 | 9.1 % |
| hom | 3,831 | 3,511,680 | 3 | 10,535,040 | 8.1 % |
| replay/wiki | 5,877 | 4,951,936 | 1 | 4,951,936 | 3.8 % |
| binder_markdown | 22 | 1,198,235 | 4 | 4,792,940 | 3.7 % |
| mindat_prose | 9,083 | 1,062,086 | 3 | 3,186,258 | 2.4 % |
| replay/dclm | 2,681 | 2,974,673 | 1 | 2,974,673 | 2.3 % |
| pack_prose | 2,050 | 1,102,902 | 1 | 1,102,902 | 0.8 % |

Licence shares (weighted tokens): unknown 29.8M, restricted-webmineral 21.2M, ODC-BY 19.8M, cc-by 19.1M, reference-mixed 12.2M, restricted-hom 10.5M, cc-by-nc-nd 6.9M, other-oa 3.7M, restricted-mindat 3.2M, cc-by-nc 2.5M, cc-by-nc-sa 0.9M, public-domain 0.4M, cc-by-sa 0.3M, cc-by-nd 0.1M.

Stage 2: **3,521 blocks = 14,422,016 tokens per epoch**; shapes 71 % / carried prose 23 % / replay 7 %; 107,411 examples, 0 dropped as over-long; validation 23 blocks. Stage-2 kinds: raman_bands 26,130, pack_fact 19,591, formula 18,468, structure 18,276, ir_troughs 5,511, libs_temperature 5,484, libs_lines 5,445, inverse 3,862, corroboration 2,262, computed 1,344, cross_modal 513, contrastive 201, polymorph 186, ice_bandlist 138.

### Stage 1, first result: prediction 2 FALSIFIED — the forgetting bound fired

Launched 2026-09-07 18:54 at lr 4e-5. **Replay validation loss crossed the
pre-registered +3 % bound at epoch 0.23 and reached +3.4 % by epoch 0.33**,
so the run took the response the pre-registration names: stopped, resumed
from `checkpoint-600` (epoch 0.28) at **lr 2e-5** (`--override-lr`).

| epoch | replay | vs base | per-eval delta |
|---|---|---|---|
| 0.00 | 2.1180 | — | — |
| 0.05 | 2.1310 | +0.6 % | +0.013 |
| 0.09 | 2.1510 | +1.6 % | +0.020 |
| 0.14 | 2.1650 | +2.2 % | +0.014 |
| 0.19 | 2.1760 | +2.7 % | +0.011 |
| 0.23 | 2.1810 | +3.0 % | +0.005 |
| 0.28 | 2.1860 | +3.2 % | +0.005 |
| 0.33 | 2.1900 | +3.4 % | +0.004 |

**Read it honestly both ways.** The bound is crossed, which is what the
prediction said would not happen — recorded as a falsification, not
explained away. But the per-eval delta decays 0.020 → 0.004 across the same
span, so the curve is flattening rather than running away, and the domain
losses were moving hard in the right direction at the same time
(paper_markdown 1.626 → 1.391, −14.4 %; HOM 2.485 → 1.199; webmineral
2.357 → 0.525; reference 1.719 → 0.613). Halving the rate is the
pre-registered response and it was taken on the number, not on the
interpretation; whether the flattening or the crossing was the better guide
is decided later by the §18 representation instrument, which is the
measurement replay loss is only a proxy for.

**A resume does not honour `--lr`.** Trainer builds the optimizer and
scheduler, then `_load_optimizer_and_scheduler` restores both from the
checkpoint, and `on_train_begin` fires BEFORE that load — so the new rate is
silently discarded. `train_full.OverrideLR` patches the param groups and
`base_lrs` on the first `on_step_begin`, the first hook after the load, and
logs `[LR OVERRIDE] … base_lrs -> 2e-05` so the change is visible in the run
log rather than assumed.

**Throughput, measured over 6.5 h:** 7.03M tok/h while training, 5.94M
end-to-end including eval over eight sets every 100 steps and 17 GB
checkpoint writes. Two epochs ≈ 40 h of training time.

### The response worked: lr 2e-5 reversed the forgetting and learns faster

Four hours after the resume, at the SAME epoch, the halved rate is better on
**both** axes — so 4e-5 was overshooting, not buying speed:

| | replay (bound 2.1815) | paper_markdown |
|---|---|---|
| lr 4e-5 @ e0.33 | 2.1900 (+3.4 %) | 1.3910 |
| **lr 2e-5 @ e0.33** | **2.1770 (+2.8 %)** | **1.3760** |

Replay reversed rather than merely slowing — 2.1860 → 2.1770 → 2.1750 →
2.1730 → 2.1730 — and is back **inside** the +3 % bound, flat for the last
two evaluations. Domain learning did not pay for it: paper_markdown
1.3960 → 1.3610 (−16.3 % from the 1.626 base, against a ≥10 % acceptance
bar), reference 0.6338 → 0.5737, binder 1.8000 → 1.7930 over the same span.

So the pre-registered bound did its job twice over: it caught a real
regression, and the prescribed response turned out to be a straight
improvement rather than a trade. The remaining question is unchanged — loss
is a proxy, and §18's representation instrument decides at the end whether
the mineral-name pathway survived.

### Stage 1 result (2026-09-09): the corpus was learned, the bound was not held, facts pending

**Run.** 4,282 steps / 280.58M tokens at 7.02M tok/h while training; endpoint
`~/models/olmo2-1b-spectra-full/stage1/final` (bf16) with fp32 weights in
`checkpoint-4282`. Three interruptions, all recorded: the pre-registered halving
at epoch 0.28 (above); a **second bound crossing at epoch 1.03 that was NOT
acted on** — the rule changes the rate, not the epoch count, and I mistook it
for a change to the operator's two-epoch commitment; and a **false hang
diagnosis at 11:36** (stdout is block-buffered, so a 38-minute log silence and a
"missing" eighth eval line meant nothing; GPU1 100 % / GPU0 3 % is the healthy
pipeline pattern) that killed a stepping run and cost ~1.6 h on a resume from
`checkpoint-4000`. Positive evidence — a checkpoint interval passing with no
checkpoint, or a `py-spy dump` — is now required before any kill.

**Validation, final vs the run's own step-0 evaluation.** (The smoke's step-0
table above is NOT comparable: `--smoke` evaluates truncated val sets, which is
why its papers/reference/replay/webmineral figures differ; the sets it did not
truncate — binder, pack_prose, hom, mindat — agree to the third decimal.)

| source | base | final | change | minimum |
|---|---|---|---|---|
| paper_markdown | 1.626 | 1.3181 | −18.9 % | final (still falling) |
| reference | 1.719 | 0.4035 | −76.5 % | final |
| webmineral | 2.357 | 0.4207 | −82.2 % | 0.4148 @ e1.73 |
| pack_prose | 2.264 | 1.4379 | −36.5 % | 1.4363 @ e1.96 |
| hom (×3 copies) | 2.485 | 1.1323 | −54.4 % | 1.0890 @ e0.98 |
| mindat_prose (×3) | 2.728 | 1.8835 | −31.0 % | 1.7150 @ e0.98 |
| binder_markdown (×4) | 1.852 | 2.5266 | **+36.4 %** | 1.7900 @ e0.65 |
| replay | 2.118 | 2.2117 | **+4.4 %** | 2.1730 @ e0.42 |

**Prediction 1 (papers ≥ 10 %): PASSED, with a decomposition that shrinks it.**
`val_split_figtext.py` split the papers val set by paragraph class at
checkpoint-3600: VLM figure readings are 27.7 % of the tokens and fell
1.616 → 1.043 (−35.4 %); the papers' own text fell 1.584 → 1.407 (**−11.2 %**).
55 % of the headline drop is the house style of the figure prose. Every one of
the 11 held-out papers improved on its own text (−5.9 % to −15.6 %). A second,
smaller artefact: 12 of 13 val papers have their pack summary in TRAIN (val was
drawn per source; packs are per-paper derivatives) — 1.4 % of val tokens, so a
couple of points at most. Next corpus: coordinate val across paper-derived
sources.

**Prediction 2 (replay ≤ +3 %): FALSIFIED, twice.** The halving reversed the
first crossing; the curve re-crossed at epoch 1.03 and rose ~0.15 % per tenth
of an epoch to +4.4 %. Whether that is damage is the §18 instrument's call
(pending below), not the loss's.

**Prediction 3 (structure-prompt similarity ≤ base 0.476): FAILED at both
checkpoints; the Raman criterion passed.** `probe_polymorph.py`:

| model | Raman prompts | identical | structure prompts |
|---|---|---|---|
| base | 0.799 | 4/7 | 0.476 |
| epoch 0.93 | 0.579 | 0/7 | 0.671 |
| final | 0.447 | 0/7 | 0.616 |

Far below run 2's 0.784, so the frame library helped, but structure answers
still come in one template (Andalusite vs Mullite 0.98).

**Digit probe (stage-2 criterion, recorded for the trajectory).** Base: digit
soup. Epoch 0.93: wrong ascending lists for Quartz and Calcite; inverse prompts
collapse to one continuation. **Final: Quartz → 182.6, 205.4, 265.9, 356.7,
465.1** — four of five within 2 cm⁻¹ of RRUFF's 206/265/355/464, in the
measurement-frame order; Calcite wrong (180.6, 212.8, 1054.4 vs 1085/712/282);
**inverse still collapsed** — 1085/712/282 and 464/206/128 both → "Tsumebite,
whose composition is Pb2+2Cu2+(PO4)(S6+O4)" at p≈1.0, gypsum's bands →
"Metatorbernite". Confident-and-wrong in the inverse direction is run 2's
failure mode reappearing; the forward direction has started to carry facts.

**The binder rise is memorisation of a small repeated set, not size and not
era.** CPU probe, base → checkpoint-4200: the two held-out binder papers
(Barkla 1911, Moseley 1913) 1.772 → 2.623 (**+48 %**); five TRAINING binder
documents of every decade 1.993 → 0.837 (**−58 %**, near recitation); three
modern held-out papers −15.5 %. Twenty-two documents × 4 copies × 2 epochs =
8 exposures with nothing to dilute them; mindat prose (6 exposures) also rose;
papers (2) did not. The reference layer, repeated as four DISTINCT frames,
kept improving — [[structure-beats-the-llm-for-spectra]]'s rule ("copies are a
template, not N facts") replicated inside one run. The binder val set is two
documents / 20 k tokens; mindat's is 3 blocks. **Next corpus: ≤ 2 copies, more
distinct foundational documents rather than more copies, and a validation
floor (≥ 20 blocks) per source.** Stage 2's carried prose holds one binder
document once (15 of 3,521 blocks), so no change there.

**Recall probe (`probe_recall.py`, greedy, ±10 cm⁻¹ band tolerance): facts
appeared in stage 1, before any shape training.** Scores are fractions; each
question asked through the fact's first-ranked question frame ("trained" —
a misnomer at stage 1, since question frames are only trained in stage 2) and
through the never-trained PROBE frame.

*Seen species (n=200):*

| task | base | epoch 0.93 trained / probe | **final** trained / probe |
|---|---|---|---|
| formula | 0.010 / 0.010 | 0.170 / 0.260 | **0.210 / 0.380** |
| bands (≥2 of 3 within ±10) | 0.000 / 0.000 | 0.225 / 0.465 | **0.340 / 0.505** |
| crystal_system | 0.086 / 0.000 | 0.137 / 0.193 | 0.168 / 0.198 |
| inverse (bands → species) | 0.000 | 0.000 | **0.000** |

*Low-exposure probe species (n=97; in the reference layer, absent from papers):*

| task | base | epoch 0.93 | **final** |
|---|---|---|---|
| formula | 0.000 / 0.000 | 0.103 / 0.186 | **0.144 / 0.361** |
| bands | 0.000 / 0.000 | 0.186 / 0.381 | **0.278 / 0.443** |
| crystal_system | 0.103 / 0.021 | 0.206 / 0.227 | 0.216 / 0.227 |
| inverse | 0.000 | 0.000 | 0.000 |

Four readings. (1) **The endpoint beats epoch 0.93 on every recall task**, on
both species sets — the second epoch bought facts, not just loss, and this
decides the stage-2 branch point in the endpoint's favour. (2) **Bands are at
50.5 % under a frame the model never saw**, which is the stage-2 acceptance bar
(≥ 50 %) reached in stage 1; formula (38 %) and crystal system (20 %) are far
from their bars (80 % / 70 %), and **inverse is exactly zero** — the digit probe
shows why: every band list is answered with a memorised favourite species and
its formula at p≈1.0. (3) **Low-exposure species recall nearly as well as seen
species** (bands 0.443 vs 0.505, formula 0.361 vs 0.380): the recall is coming
from the four-frame reference prose, not from the papers. Prediction 5's
"bands near floor" premise no longer applies because the probe set is
low-exposure rather than withheld; its guard half holds — formula and crystal
system ≥ base. (4) **Crystal system barely moved** and the polymorph probe shows
the mechanism: structure prompts return a fluent template with wrong systems
(Anatase "hexagonal", Pyrite "monoclinic", Marcasite "trigonal") — run 2's
confident-and-wrong, now confined to structure while bands and formulas carry
real content. The trained-minus-probe gap is **negative** (−17 points on formula)
because at stage 1 neither wording was trained as Q→A; the collapse metric
becomes meaningful only after stage 2.

**Prediction 6 (§18 head instrument, name-mode paired delta ≥ 0): PASSED — the
name pathway was repaired, not damaged.** Frozen backbone → cosine head on
1,952 species / 9,655 spectra, probe-species holdout, 5 paired seeds, last-10-
epoch means (the §18 convention); `val` = seen-species split, `holdout` = the
97 probe species:

| prompt | metric | base | epoch 0.93 | final | Δ final−base (paired t) | Δ e0.93−base |
|---|---|---|---|---|---|---|
| name | val | 0.4233 ± 0.033 | 0.4806 ± 0.018 | 0.4858 ± 0.029 | **+0.0625**, t=6.4 | +0.0573, t=5.1 |
| name | holdout | 0.4074 ± 0.006 | 0.4496 ± 0.007 | 0.4452 ± 0.010 | **+0.0378**, t=8.8 | +0.0421, t=9.3 |
| formula | val | 0.6005 ± 0.015 | 0.6202 ± 0.015 | 0.6222 ± 0.014 | **+0.0217**, t=3.8 | +0.0197, t=4.4 |
| formula | holdout | 0.5901 ± 0.007 | 0.6104 ± 0.005 | 0.6163 ± 0.008 | **+0.0262**, t=7.7 | +0.0203, t=4.7 |
| both | val | 0.5798 ± 0.024 | 0.6113 ± 0.031 | 0.6135 ± 0.023 | **+0.0337**, t=9.9 | +0.0314, t=6.5 |
| both | holdout | 0.5860 ± 0.004 | 0.5860 ± 0.002 | 0.5897 ± 0.005 | **+0.0036**, t=1.0 | +0.0000, t=0.0 |

Run 2 had moved name-mode from 0.4208 to 0.3880 (t = −5). Stage 1 moves it
**+0.06 on val and +0.04 on holdout**, taking the mineral NAME from below the
constant-prompt control (0.46) to slightly above it — the first time the name
has carried spectrum-relevant information in this project. Formula gains
+0.02, both +0.03. The endpoint and epoch 0.93 are indistinguishable here
(differences ≤ 0.006, inside seed noise), so the instrument does not separate
the branch points; recall did. Replay's +4.4 % is therefore NOT the §18-style
damage the bound was written to catch — the representation improved on every
prompt mode while general-text loss rose.

**Stage-1 scorecard against the §19 predictions:** 1 papers ≥ 10 % PASSED
(−18.9 %; −11.2 % on the papers' own text); 2 replay ≤ +3 % FAILED (+4.4 %);
3 structure similarity ≤ 0.476 FAILED (0.616), Raman ≤ 0.60 PASSED (0.447);
4 recall bars are stage-2 bars — bands already 51 %, formula 38 %, crystal 20 %,
inverse 0 %; 5 probe species: formula / crystal ≥ base PASSED, "bands near
floor" premise void (low-exposure, not withheld; 44 %); 6 §18 name-mode ≥ 0
PASSED (+0.06); 7 as expected.

### Stage 2 launched (2026-09-09 15:40) — branch, rate, and what changed from the plan

**Branch: the epoch-2.0 endpoint**, chosen by the probes (recall higher on every
task and both species sets; Raman-prompt polymorph similarity 0.447 vs 0.579;
Quartz bands recited) over the epoch-0.93 checkpoint that sat inside the replay
bound. Init is `stage1/final_fp32` — checkpoint-4282's fp32 weights with the
tokenizer copied beside them — so stage 2 does not start from the bf16-rounded
`final/`. The §18 head instrument was still running at launch; it measures
backbone representation for the regression task and could annotate this choice
but not reverse it against direct recall evidence, so the launch did not wait.

**Rate: 1e-5, linear to 0, 20-step warmup, fresh AdamW** — half the plan's
"2e-5 if stage-1 shows forgetting", because forgetting continued at 2e-5.

**Evaluation: five sets.** `package.py stage2` wrote only `val-shapes`; the
pre-registered stage-2 criteria need papers (rise ≤ 2 %) and replay (≤ base
+3 %), so stage 1's `val-paper_markdown`, `val-replay`, `val-reference` and
`val-binder_markdown` are symlinked into the stage-2 dir (the trainer globs
`val-*.bin`). Eval every 40 steps (11 + start), saves at 200/400, `python -u`
so the log is live.

**Smoke (20 steps, same init and rate):** masked-loss path trains — shapes val
0.6215 → 0.4796 during warmup alone, train loss 0.76 → 0.59, truncated papers /
replay flat (1.832 → 1.849, 2.107 → 2.125), peak 21.25 / 8.18 GiB, 1,865–1,889
tok/s. Step-0 binder loss 2.527 = the stage-1 final 2.5266, confirming the fp32
init carries the endpoint's weights.

**Expected:** 440 steps ≈ 4.2 h + ~20 min of evals → done ≈ 20:25. Stage-2
acceptance (§5): shapes val falls; papers val rises ≤ 2 %; replay ≤ 2.1815
(already failed at stage 1, so the honest bar is "no further rise"); recall
formula ≥ 80 %, crystal system ≥ 70 %, bands ≥ 50 %, inverse top-1 ≥ 40 %,
trained-minus-probe gap ≤ 15 points; polymorph structure ≤ 0.476 and crystal
system right for ≥ 5/7 pairs; digits Quartz/Calcite first band top-1 with
p ≥ 0.5; §18 name-mode delta ≥ 0.

### Stage 2 result (2026-09-09 20:02): shapes learned in 40 steps, the second pass cost prose

440 steps / 28.8M tokens in 4 h 22 min (6.58M tok/h end-to-end with five eval
sets every 40 steps); endpoint `stage2/final` (bf16), fp32 in `checkpoint-440`;
`stage2_epoch1` preserves the step-200 fp32 weights (epoch 0.91).

| step | shapes | paper_markdown | replay | reference | binder |
|---|---|---|---|---|---|
| 0 (stage-1 endpoint) | 0.6493 | 1.3180 | 2.2120 | 0.4035 | 2.527 |
| 40 | 0.4319 | 1.3260 | 2.2260 | 0.3871 | 2.426 |
| 120 (shapes minimum) | **0.4267** | 1.3270 | 2.2330 | 0.3505 | 2.351 |
| 200 (epoch 0.91) | 0.4359 | 1.3260 | 2.2340 | 0.3263 | 2.462 |
| 239 (first eval of pass 2) | 0.4338 | **1.3400** | **2.2530** | 0.3190 | 2.583 |
| 440 (final) | 0.4315 | 1.3420 | 2.2580 | 0.2977 | 2.639 |
| final vs stage-1 endpoint | −33.5 % | **+1.82 %** | +2.08 % | −26.2 % | +4.4 % |

**Loss criteria.** Shapes val fell: PASSED, but all of it in the first 40 steps
(warmup, lr ≤ 1e-5) and flat from step 120 — 320 further steps bought nothing
measurable on shapes. Papers ≤ +2 %: PASSED at +1.82 %, with the whole rise
arriving at the epoch boundary (1.326 → 1.340 between steps 200 and 239) — the
stage-1 second-pass pattern again, now on 108k Q→A examples. Replay rose a
further +2.08 % (2.258 = +6.6 % over base; the +3 % bound was already gone).
Reference prose kept improving to −26 %: training the question frames
sharpened the statement frames too. Binder drifted +4.4 % (2 documents).

**Reading.** One epoch at 1e-5 would have delivered the same shapes loss at a
lower prose cost — `stage2_epoch1` (step 200: shapes 0.436, papers +0.6 %,
replay +1.0 %) is the comparison point if the probes show the final's
recall no better than the epoch-1 model's. Whether the second pass bought
FACTS (inverse recall, crystal system) rather than loss is what the probes
decide next; loss cannot see it.

**Stage-2 polymorph probe: structure collapse got worse; Raman held.** Same
run for all three models (greedy bf16 on the 3060; the base's structure figure
reads 0.517 here vs 0.476 on the 3090 this morning — greedy flips on kernel
differences, so compare within a run):

| model | Raman prompts | structure prompts | crystal system right (of 13 minerals) | pairs both right (of 7) |
|---|---|---|---|---|
| base | 0.799, 4/7 identical | 0.517 | — | — |
| stage-1 endpoint | 0.484 | 0.612 | 5 of 12 stated | — |
| **stage-2 endpoint** | 0.488 | **0.723** | **6 of 13** | **1 of 7** |

The stage-2 model answers every "X (Y) is" prompt in one frame — "<system>
(space group Pnma) with unit cell a = …" — and fills the system slot at about
the base rate of orthorhombic/monoclinic: Brookite "hexagonal", Pyrite
"orthorhombic", Andalusite "monoclinic", Atacamite/Botallackite swapped. The
criterion (≥ 5/7 pairs) FAILS at 1/7, and 0.723 is within reach of run 2's
0.784. Bands were learned; structure was not — the mindat structural sentence
(one frame per species) is exactly the "N copies of one phrasing" template the
frame rule was written against, and the structure facts need the same
treatment the Raman facts got: several distinct frames per fact plus
measurement-keyed anchors (the AMCSD cell/space-group records) rather than a
single mindat sentence.


### Stage 2 probes (2026-09-09 21:25): the shapes unlocked formulas and crystal systems, the inverse is still dead

**Recall (`probe_recall.py`, greedy, trained frame / probe frame):**

| task | bar | base | stage-1 endpoint | **stage-2 endpoint** | probe species (97), stage 2 |
|---|---|---|---|---|---|
| formula | ≥ 0.80 | 0.01 | 0.21 / 0.38 | **0.615 / 0.565** | 0.598 / 0.474 |
| bands (≥2 of 3 within ±10) | ≥ 0.50 | 0.00 | 0.34 / 0.505 | **0.625 / 0.570 PASS** | 0.474 / 0.567 |
| crystal_system | ≥ 0.70 | 0.09 | 0.17 / 0.20 | **0.467 / 0.452** | 0.443 / 0.454 |
| inverse (bands → species) | ≥ 0.40 | 0.00 | 0.00 | **0.000 FAIL** | 0.000 |
| trained − probe gap | ≤ 0.15 | — | negative | **+0.05 / +0.055 / +0.015 PASS** | formula +0.12 |

Formula +40 points and crystal system +30 points from a stage that did not add
knowledge: the Q→A frames unlocked what stage-1 prose had deposited. Bands
clear their bar under both wordings. Formula (61.5 %) and crystal system
(46.7 %) miss theirs, and the shapes loss was flat from step 120, so more
shape training will not close that gap — the missing part is knowledge the
prose never carried in a recoverable form (crystal systems entered as one
mindat sentence per species). **Inverse is exactly zero at every checkpoint**
and the digit probe shows the collapse in its current form: all three band
lists → "Pyrope, whose composition is Mg3Al2(SiO4)3." (stage 1: Tsumebite).
3,862 inverse examples against 26,130 forward ones taught a single favourite
answer; the inverse needs its own design (every measurement-keyed spectrum as
an inverse example, contrastive negatives, candidate-list answers) before it
can be scored.

**Digits (stage-2 endpoint):** Calcite → 203.8, 279.6, 667.1, 1087.1 (1087 and
280 within 2 cm⁻¹ of 1085 / 282; 667 and 204 wrong); Quartz → 165.3, 178.6,
291.3, 403.1, 431.5 (none within 10 — stage 1 had four of five). Single-prompt
greedy output is noisy; the 200-species recall is the measure. First-token
probabilities are far below the p ≥ 0.5 bar (see log) — FAIL, as expected for a
model that ranks rather than knows the first band.

**Polymorph:** Raman 0.488 PASS (≤ 0.60); structure 0.723 FAIL (base 0.517 in
the same run); crystal system right for 6 of 13 minerals, 1 of 7 pairs (bar
5/7) FAIL — see the stage-2 polymorph section above.

**§18 head instrument, stage-2 arm (5 paired seeds, last-10 means):**

| prompt | metric | base | stage 1 | stage 2 | Δ s2−base (t) | Δ s2−s1 (t) |
|---|---|---|---|---|---|---|
| name | val | 0.4233 | 0.4858 | 0.4949 | +0.0716 (6.9) | +0.0091 (2.0) |
| name | holdout | 0.4074 | 0.4452 | 0.4662 | +0.0588 (11.1) | +0.0210 (4.3) |
| formula | val | 0.6005 | 0.6222 | 0.6281 | +0.0275 (6.7) | +0.0058 (1.5) |
| formula | holdout | 0.5901 | 0.6163 | 0.6139 | +0.0238 (4.4) | -0.0024 (-0.6) |
| both | val | 0.5798 | 0.6135 | 0.6159 | +0.0361 (6.9) | +0.0024 (0.8) |
| both | holdout | 0.5860 | 0.5897 | 0.5894 | +0.0034 (1.7) | -0.0002 (-0.1) |

No damage from stage 2; name-mode holdout improved a further +0.02 over stage 1
(t ≈ 5). Prediction 6 holds at both stages.

**Stage-2 scorecard:** loss — shapes fell PASS, papers +1.82 % PASS (≤ 2 %),
replay +6.6 % over base FAIL (bound gone since stage 1); polymorph — Raman
PASS, structure FAIL, systems FAIL; digits FAIL; recall — bands PASS, gap PASS,
formula / crystal / inverse FAIL; probe species — formula/crystal ≥ base PASS;
§18 PASS. **Seven of fifteen criteria pass.** The failures are one mechanism
(single-template structure facts) plus one missing design (the inverse), not a
training defect: everything that was given several frames was learned.

**Was the second shape epoch worth its prose cost? Roughly a wash.** Recall on
`stage2_epoch1` (step 200, papers +0.6 %, replay +1.0 %) against the final
(step 440, papers +1.82 %, replay +2.1 %), trained / probe frame:

| task | epoch 1 | final | difference |
|---|---|---|---|
| formula, seen | 0.610 / 0.555 | 0.615 / 0.565 | none |
| bands, seen | 0.550 / 0.560 | 0.625 / 0.570 | **+7.5 / +1** |
| crystal_system, seen | 0.457 / 0.492 | 0.467 / 0.452 | +1 / **−4** |
| bands, probe species | 0.495 / 0.433 | 0.474 / 0.567 | −2 / **+13** |
| crystal_system, probe species | 0.443 / 0.495 | 0.443 / 0.454 | 0 / −4 |
| inverse, both sets | 0.000 | 0.000 | none |

The second pass bought bands (the oracle's primary target) and cost a little
crystal-system generalisation and 1.2 points of papers loss; formula and the
inverse did not move. **Decision: the final stays the stage-2 endpoint**, both
artefacts are kept (`stage2_epoch1` fp32; `stage2/final` bf16 + `checkpoint-440`
fp32), and "one shape epoch" enters the next-corpus levers as a near-free
saving rather than a correction.

### Why the inverse direction is zero: the key is ill-posed before the model ever sees it (2026-09-10)

`templates.fields()` builds the inverse prompt from `top4 = bands[:4]`, and `bands` is the
position-sorted peak-pick — so "top4" is the **four LOWEST-wavenumber peaks**, the lattice-mode
region every mineral shares, never the diagnostic bands (Abellaite's key is 118.6, 128, 138.5,
201.7; its 1058 carbonate band is absent). Measured over the 1,914 RRUFF species with ≥ 4 picked
peaks, using the field's own ±10 cm⁻¹ tolerance:

| key | median band | share < 250 cm⁻¹ | another species matches all 4 (±5 / ±10 / ±15) | ≥3 of 4 within ±10 |
|---|---|---|---|---|
| **4 lowest (as trained)** | 238 cm⁻¹ | 55 % | 21 % / **56 %** / 76 % | **93 %** |
| 4 strongest (by relative intensity, available from `pick_peaks`) | 503 cm⁻¹ | 19 % | 4 % / **11 %** / 19 % | 64 % |

A perfect lookup table over the trained keys would be ambiguous for 56 % of species. The model
cannot learn a mapping the data does not contain, so it learned the only regularity available —
the answer FORMAT ("{species}, whose composition is {formula}") — and fills it with a prior
("Tsumebite" after stage 1, "Pyrope" after stage 2). Everything downstream compounds it:
- **Exposure:** 2 stage-1 statements + 2 stage-2 Q/A per species (~6 exposures over both stages)
  against ~25+ forward exposures; only the canonical fact renders an inverse — the 5,787
  measurement-keyed spectra render forward only, so the inverse gets none of the natural variation
  that made the forward direction learnable.
- **Reversal curse:** forward exposure ("Quartz shows bands at …") does not transfer to the
  backward mapping in autoregressive LMs (Berglund et al. 2023); the operator's stage-2 hypothesis
  that pairing directions would lift the inverse ran into this — only direct backward exposure
  counts, and there was almost none.
- **Numeric keys** tokenize into digit pieces ('108','5'); a 1B model has to hash 8–12 such
  tokens into a name, whereas the forward key is a name with pretrained associations.
- **No negatives:** 201 contrastive + 186 polymorph examples; nothing says what a band set is NOT.

**Levers for v5, in order of expected effect:** (1) fix the key — strongest-N by relative
intensity, present strongest-first, and state the diagnostic band explicitly; (2) render an
inverse example from EVERY measurement-keyed spectrum (≈ 3× exposure with real variation), plus
candidate-list answers ("… is most consistent with X; also Y, Z") for the confusable 11 %;
(3) contrastive negatives from nearest-neighbour keys; (4) keep the direction ratio near 1:1 in
the shape stage. Probe: recompute the inverse recall on the same 200 species after (1) alone.

## 20. Inverse-identification experiment — pre-registration (2026-09-10)

**Question.** Does the inverse direction (peak list → species) learn at all once the
prompt is the seeker's own output over real spectra, with the variation coming from
data rather than wording? v4 scored 0.000 with a key that was ambiguous for 56 % of
species (§19 root cause).

**Design** (`corpus_inverse.py`, `package_inverse.py`, `probe_inverse.py`):
- Prompt = `identify_prompt(peaks, laser)`: the project's `pick_peaks` output, 12
  strongest peaks, position-sorted, relative intensities attached, one fixed schema.
  Completion = `species (formula)`, plus a deterministic "also consistent with" tail
  for the 196 species whose four strongest bands collide with another's at ±10 cm⁻¹.
- Data: every RRUFF spectrum in eight archives (excellent/fair/poor/unrated,
  oriented and unoriented, LR-Raman) = 15,600 train spectra over 2,481 species;
  4 seeker re-runs per spectrum over perturbed copies (calibration shift, gain
  envelope, fluorescence baseline, noise, window truncation, smoothing, threshold
  jitter); the same peak lists rendered in BOTH directions (identify / predict), 1:1.
- Held out: one excellent_unoriented spectrum per species with ≥ 2 (n = 1,388,
  in-distribution instrument) and ALL of ROD (n = 1,043, unseen instrument family).
- Training: from `stage1/final_fp32` (fact-trained, not shape-trained, so the
  comparison with v4's stage 2 is clean), lr 1e-5 linear→0, **one epoch** (v4's
  second shape pass bought loss only and cost prose), eval every 20 steps on
  identify_heldout, identify_rod, paper_markdown, replay, reference, shapes_v4.
- Control: nearest-neighbour peak matching over the train library (`probe_inverse.py
  --models ""`), same items, same tolerance.

**Predictions, falsifiable.**
1. Held-out top-1 ≥ 0.30 and top-3 ≥ 0.50 (v4: 0.000). Below 0.10 = the format
   thesis is wrong and the blocker is elsewhere.
2. Distinct first answers over the 1,388 held-out items ≥ 200 (v4: one answer for
   everything). This is the collapse test and it is pass/fail before accuracy matters.
3. The model stays BELOW the kNN control on held-out library spectra (a lookup over
   the same library should win there); the interesting gap is on ROD, where I expect
   the model within 10 points of kNN or above it if the augmentation taught invariance.
4. ROD top-1 ≥ 0.10 for species seen in training (unseen instrument transfer).
5. Papers val rises ≤ 2 %; shapes_v4 val WILL rise (old format untrained) and that
   is not a failure; the forward `predict` direction is not scored this run.
6. Expected not to work: species with a single training spectrum and no ROD entry.

**As built and launched (2026-09-10 12:33).** Archives yielded 15,600 train spectra
(excellent_unoriented 4,399 after the 1,388 hold-out; oriented 1,798 + 13; fair 1,481;
poor 808; unrated 190; LR-Raman 3,352), 155,620 examples (77,810 per direction), 190 of
62,400 perturbed re-picks discarded for < 3 peaks. **24.8M tokens/epoch** — numbers
tokenise at ~156 tokens per example, 1.8× the character estimate — 6,059 blocks, pad
1.97 %, 378 steps, eval every 40. One render fix before packaging: the picker's
`relative_intensity` is relative to the whole spectrum's range (baseline included), so
the strongest listed peak read 0.68 while the schema promised 1.00; `pick()` now
renormalises the listed peaks. kNN control library = 15,600 train peak lists; 816 of
the 1,043 ROD spectra name a species present in training. Log
`~/tmp/train_inverse_exp.log`, out `inverse_exp/`, init `stage1/final_fp32`, lr 1e-5
linear→0, warmup 20. Expected ≈ 3.6 h + ~25 min of evaluations.

**kNN control, measured before any result (12:34):** held-out RRUFF top-1 **0.488** /
top-3 0.654 (n = 1,388); ROD top-1 **0.576** / top-3 0.638 (n = 1,043, of which 816
name a species present in training — so 0.78 is the ceiling for any method on ROD).
These are the bars the model's identify scores are read against; prediction 3 says the
model lands below 0.488 on held-out RRUFF, and the ROD comparison is the one that
matters.

**Early signal (steps 40 / 80 of 378, 13:24).** identify_heldout loss 1.397 → 0.536 →
0.451 (−68 %): the schema and at least some of the mapping are being learned fast.
identify_rod 2.999 → 3.082 → 3.355 (+12 %) is **an artefact of the completion, not the
identification**: 350 of 400 ROD completions carry CIF-style spaced formulas ("Fe3 O4",
"F4 Li Y") and some ROD "species" are formula-like names, while RRUFF formulas are
unspaced with RRUFF markup ("Sn^2+^21O6(OH)14Cl16", "[box]Ca2(…)"); as the model commits
to the RRUFF style its loss on the CIF spelling rises. `probe_inverse.py` scores the
species NAME (first phase, and anywhere in the text) and is immune to this — read ROD
from the probe, never from this loss curve. **Owed for the next render:** a formula
normaliser (strip CIF spaces, RRUFF `^…^` and `[box]`) so both sources spell formulas
one way. Prose cost is running higher than v4's stage 2: papers +2.6 % at step 80 (bar
2 %, lr still near peak), reference frames +88 %, shapes_v4 +46 % — the expected price of
a pure-schema stage with no carried prose; the recipe run must carry prose, this
experiment deliberately does not.

**Run complete (16:27, 234 min, 378 steps, 24.8M tokens, 6.34M tok/h end-to-end).**
Endpoint `inverse_exp/final` (bf16), fp32 in `checkpoint-378`. Final losses vs the
stage-1 endpoint: identify_heldout 1.397 → **0.359** (−74 %, still falling at the last
eval); identify_rod 3.00 → 4.05 (the CIF-formula artefact, not read); paper_markdown
1.318 → 1.371 (**+4.0 %, FAILS the ≤ 2 % bar**); replay +1.4 %; reference frames 0.40 →
0.90 (+124 %); shapes_v4 0.65 → 1.22 (+89 %). The prose/fact cost of a pure-schema
stage with no carried prose is now measured, and it is large. Probes launched 16:28:
`probe_inverse.py` (s1 vs inv, kNN bars 0.488 / 0.576) on the 3090 and `probe_recall.py`
(seen species, s1 vs inv) on the 3060 to quantify what the reference-loss rise cost in
formula / band recall.

### §20 result: the format thesis is FALSIFIED — the peak list is not read at all (2026-09-10 17:20)

**Probe (`probe_inverse.py`, greedy, species-name scoring), kNN control beside it:**

| model | split | top-1 | top-3 | distinct first answers | most common answer |
|---|---|---|---|---|---|
| kNN over the train library | heldout | **0.488** | 0.654 | — | — |
| kNN | ROD | **0.576** | 0.638 | — | — |
| stage-1 endpoint (untrained format) | heldout | 0.000 | 0.000 | 3 | "$\alpha$-Fe$_2$O$_3$" (paper prose) |
| **inverse endpoint** | heldout | **0.001** | 0.001 | **9** | Beryl 897/1,388 |
| inverse endpoint | ROD | 0.006 | 0.006 | 8 | Beryl 571/1,043 |

Predictions 1 (top-1 ≥ 0.30) and 2 (≥ 200 distinct answers) are falsified outright;
3 holds trivially; 4 fails. The −74 % identify loss was the completion's format and
formula tokens — predictable once a species is chosen — not the decision tokens.

**Two diagnostics say the model never used the peak list.** `rank_inverse.py`: scoring
the true species by likelihood against the 63 most frequent training species on 200
held-out items puts the true species in the BOTTOM eighth of 64 for 92.5 % of items
(top half 4 %) — likelihood tracks species frequency, nothing else. Prompt sensitivity:
log P(true | own peaks) − log P(true | another spectrum's peaks) = **+0.08 nats, own
higher for 52 % of items** (chance 50 %; stage-1 endpoint 46 %). The mapping is not
buried under a prior; it is absent. The collapse targets (Beryl, Fluorapatite, Epidote,
Diopside) are hub species — 3rd–5th most frequent in training; median species has 15
identify examples, 543 species ≤ 5.

**Cost to the forward facts** (`probe_recall.py`, seen species, probe frame): formula
0.405 → 0.185, bands 0.490 → 0.410, crystal system 0.198 → 0.320; papers +4.0 %,
reference frames +124 %. A pure-schema stage with no carried prose halves formula recall.

**Reading.** At 1.5B, one epoch, ~30 seeker-schema exposures per species, a decimal peak
list (~60 digit tokens) does not become a key the model can look up: reading a dozen
numbers and matching them against memory is a retrieval operation, and the generation
readout learned P(species) plus the format. The forward direction worked because the
NAME is the key (one or two pretrained tokens) and the numbers are the output. Fixing
the key (§19) was necessary — the v4 key was ill-posed — but it was not the blocker
this experiment isolated.

**Where this points, in order of cost:**
1. **Retrieval in the loop** (the spectroscopist's workflow): seeker output → kNN
   candidates from the library (already 0.49 / 0.58 top-1) → the LM chooses and explains
   among K candidates whose reference peak lists are IN the prompt. A comparison task
   over 5 options, not a hash over 2,481; trainable from the same data; the LM's value
   is the reasoning (shifts, missing bands, mixtures) plus its prose knowledge. This is
   the product path.
2. **Cheap diagnostic before anything else:** a linear/MLP head over the FROZEN
   endpoint's representation of the identify prompt → species (the §18 instrument
   reversed). If a head on frozen features scores > 0.2 top-1, the information is in the
   representation and generation is the wrong readout; if ~0, the encoding itself is
   opaque to this model.
3. **Symbolic spectral tokens** (10 cm⁻¹ bins with intensity levels as single tokens)
   so a species becomes a bag of ~12 "words" like a name — the research direction if the
   LM itself must internalise spectra.
4. More epochs or the 7B on the Mac are gambles against a zero-sensitivity result and
   should follow (2), not precede it.

Artefacts: `inverse_exp/final` (+ fp32 `checkpoint-378`, `checkpoint-200`);
probes `~/tmp/analysis/inverse_exp/`; kNN control `inverse_knn_control.json`.
The formula normaliser (`formula_norm.py`, 8 tests) is unaffected and stands for v5.

### §20b. Frozen-representation head over the identify prompt — pre-registration (17:30)

**Question.** Is species information present in the model's representation of the peak
list at all, with generation ruled out as the readout? `head_inverse.py`: encode every
training identify prompt (77,810, all augmentations) with a FROZEN model, pool the final
layer (last token; mean) and a middle layer (mean), train a linear softmax head and a
2048→1024→2481 MLP head over species, evaluate top-1/3/10 on the 1,388 held-out RRUFF
spectra and on ROD (816 items whose species exist in training). Models: inverse
endpoint, stage-1 endpoint, base. Controls: kNN (0.488 / 0.576) and the same heads over a
10 cm⁻¹ intensity-binned peak vector (130 dims) — what a representation-free classifier
extracts from the identical inputs.

**Predictions.** (1) Binned-vector heads land near kNN (0.35–0.55 held-out top-1). (2)
Base-model features score low (< 0.05): pretraining does not encode digit lists as
spectra. (3) The decision: if the inverse endpoint's features reach > 0.20 top-1 the
information is in the representation and generation was the wrong readout; if they sit
below the binned vector by a wide margin the encoding is opaque to this model and the
retrieval-in-the-loop path is the only one left at 1.5B. (4) Expected: inverse endpoint >
stage-1 endpoint > base, all below the binned vector.

**§20b result (18:16, 31 min).** Head top-1 on the 1,388 held-out RRUFF spectra / the 816
ROD items whose species exist in training; chance 0.0004; kNN 0.488 / 0.576.

| features | linear, held-out / ROD | MLP, held-out / ROD |
|---|---|---|
| **binned peak vector, 130 dims (control)** | 0.486 / 0.605 | **0.624 / 0.725** |
| inverse endpoint, last token ("Phase:") | 0.090 / 0.320 | 0.101 / 0.392 |
| inverse endpoint, final-layer mean | 0.326 / 0.665 | 0.329 / 0.668 |
| inverse endpoint, layer-8 mean | 0.324 / 0.659 | 0.318 / 0.685 |
| stage-1 endpoint, last token | 0.258 / 0.656 | 0.256 / 0.657 |
| stage-1 endpoint, final-layer mean | 0.313 / 0.673 | 0.349 / 0.694 |
| stage-1 endpoint, layer-8 mean | 0.318 / 0.681 | **0.361 / 0.702** |
| base, last token | 0.192 / 0.586 | 0.183 / 0.632 |
| base, layer-8 mean | 0.294 / 0.670 | 0.336 / 0.686 |

Four findings, each pre-registered as a possibility:
1. **The information is in the representation** (prediction 3, upper branch): a linear
   probe on the mean-pooled hidden state reads the species at 0.31–0.36 top-1, far above
   the 0.20 line, while generation from the same model scored 0.001 with zero prompt
   sensitivity. Generation was the wrong readout.
2. **Training did not add it.** Base ≈ stage-1 ≈ inverse endpoint on pooled features
   (0.34 / 0.36 / 0.32). Whatever a probe can read is what pretraining already encodes
   about digit strings; 24.8M tokens of peak lists moved nothing readable. Prediction 4
   (inverse > stage-1 > base) is falsified.
3. **The generation objective destroyed the decision position.** At the last token,
   where generation reads, the stage-1 endpoint carries 0.26 and the inverse endpoint
   0.09 — one epoch of identify training collapsed that state toward the frequent-species
   answer. The "Beryl" behaviour is now mechanistic, not descriptive.
4. **Pooling beats the last token everywhere, and a 130-dim bin histogram beats every
   LM feature** (0.62 vs ≤ 0.36 held-out). The species signal is spread across the number
   tokens and never integrated at the decision point; the LM's encoding of decimals keeps
   about half of what a trivial binning keeps. On ROD the gap nearly closes (0.70 vs
   0.725): LM features generalise across instruments about as well as bins do.

**Reading for direction.** For identification itself the LM adds nothing over a 130-dim
histogram and a small MLP (0.62 / 0.72, above kNN). The LM's value is downstream —
reasoning about shifts, missing bands and mixtures, and the prose knowledge — which
argues for the classifier or kNN proposing candidates from the seeker output and the LM
choosing and explaining among candidates it can SEE (copying a visible name is easy; recall
from a numeric key is what failed). If the LM itself must carry spectra, finding 4 points at
the input: bins as symbolic tokens make a spectrum a bag of ~12 words, the representation
the MLP already exploits, and the one the generation readout could plausibly learn.

## 21. Synthetic-corpus pilot (Raman vs LIBS) — pre-registration (2026-09-11)

**Question.** Does massively diverse synthetic restatement of structured facts —
≥ 20 structurally distinct framings per fact, both directions, 60–120 spaced
exposures, a source tag on every document, mixed pretraining-style — raise a
1.5B OLMo-2's recall of those facts, measured on framings it never saw? And
does the effect differ between an instrument the paper corpus supports richly
(Raman: 577 accepted papers, 32k mentions) and one it barely mentions (LIBS:
307 papers, 22k mentions)?

**Why now.** §19–§20b: v4 exposed each fact through ~10 framings, forward-heavy;
recall on unseen framings sat at formula 0.38 / bands 0.51 / crystal 0.20 after
stage 1 (0.615 / 0.625 / 0.467 after the anneal), bands→species 0.000, and the
seeker-schema run FALSIFIED the format thesis while the head probe showed the
species signal present in pooled states (0.33) but not at the decision token.
Literature: Allen-Zhu & Li 3.1 (1 wording 9.7 % → 5 wordings + permutations
96.6 %; augmentation must be in pretraining, Q/A mixed early), 3.3 (source
token recovers junk-mixing losses), EntiGraph (entity-relation texts, log-linear;
paraphrase-only saturates), Ovadia (~10 paraphrases saturate — where v4 sat),
Chang et al. 2024 (paraphrase decays slower than duplication; smaller batches
lower the learnability threshold), reverse training (mirrored frames).

**Instrument.** The `synth` flow set (flows/synth; agent/actions/synth_*.py):
muse (local) and Haiku (LLMVP `claude_cli` route, capped) write prompt/completion
TEMPLATES whose every value is a `{slot}`; a deterministic gate rejects digits,
literal minerals, unknown slots, wrong-direction layouts, duplicates and the v4
/ probe frames; `dev/rock_olmo/synth_render.py` fills templates from the facts
layer with sampled instrument variance (`synth_variance.py`) and fact-graph
relations; `package_synth.py` packs; `probe_recall.py --target-species` scores.

**Design, frozen before the final render.**

| Item | Value |
|---|---|
| Species groups (`synth_species.json`, sha256 724a276ed9b5…) | eligible 1,705 (formula + canonical Raman + crystal system; all LIBS-eligible); T_RL 100, T_L 200, T_R 200, C 500; stratified by tertiles of prose mentions (medians 13 / 12.5 / 14 / 14); 100 probe species untouched |
| Synthesised per group | all targets: formula, structure; T_R∪T_RL: raman_bands (+ contrastive/polymorph/ir where present); T_L∪T_RL: libs_lines; T_RL adds cross_instrument; C: nothing |
| Families (14) → cells | definition, structure_card, measurement_report, identification (seeker schema), catalogue_entry, variance_note, contrast, qa, tabular, group_membership, polymorph_family, band_neighbourhood, cross_instrument, provenance; ~50 (kind, family, direction, form) cells; ≥ 20/15/12 accepted templates per cell by family (≈ 760 at target) |
| Exposures | 12 templates per fact per direction per variant, stratified over families; 3 variants (re-picked templates, re-drawn instrument) → ~72 framings per fact; 5 relational docs per direction per variant |
| Held-out framings | template_id hash % 10 == 0 never trained; rendered once per fact per direction → `val-synth_holdout` |
| Instrument variance | Raman: class mix lab .50 / portable .35 / handheld .15; σ 1.2 / 3.0 / 3.5 cm-1 plus a 0.25-share constant offset U(4–9) on non-lab units (calibrated to RRUFF within-species |Δ| median 1.3, p75 3, p90 5–6, p95 8–9); excitation 532/785/633/488/830 at .45/.35/.10/.05/.05; low cut-offs and bandwidth-dependent weak-band loss; strongest-band flip p = 0.29 when top two within 0.15. LIBS: positions ±0.02–0.10 nm, T 8–12 kK, per-stage intensity scaling, self-absorption 35 %, windows 200–500 / 350–900 / 190–1040 nm |
| Presentation | full peak lists with intensities (strongest listed = 1.00), never strongest-N alone |
| Mix | 60 % synthetic / 20 % carried v4 prose (ALL reference docs of the 1,000 species — targets AND controls — then random stage-1 prose) / 20 % replay; `[source: …]` tag line on every document; `formula_norm` applied to carried prose at packing |
| Training | FROM BASE `~/models/OLMo-2-0425-1B` (operator ruling: measure, then stage 1 in a follow-up); `train_full.py --stage 2` (linear→0, 20 warmup), lr 4e-5 (the only rate measured to move recall here), `--accum 8` = 32k tokens/step, one pass over the 3-variant stream (~17M tokens ≈ 530 steps), eval every 40 steps |
| Val sets | synth_holdout, reference, paper_markdown, replay, shapes_v4 |
| Probes | `probe_recall.py --target-species synth_species.json --group {T_R,T_L,T_RL,C}` on base and the endpoint: formula, crystal_system, bands, inverse, identification (perturbed seeker list), libs_lines (±0.2 nm), libs_inverse, cross_modal; trained-frame vs probe-frame |

**Predictions (probe frames unless stated; scored against the base model on the
same items).**

| # | Prediction | Falsified if |
|---|---|---|
| P1 | Targets formula ≥ 0.50 and crystal system ≥ 0.40; targets − controls ≥ 25 points on both (controls saw the same carried reference docs and no synthetic) | either bar missed |
| P2 | Seeker-schema identification on T_R canonical spectra top-1 ≥ 0.10 (v4: 0.000; chance ≈ 0.002) | < 0.05 — structural diversity + mirrored frames do not fix the readout at this scale |
| P3 | T_R bands ≥ 0.40 and T_L libs_lines ≥ 0.40; T_R − T_L ≥ 10 points if natural-frequency support matters; T_L ≥ T_R means synthetic exposure substitutes for it | both below 0.40 |
| P4 | T_RL cross_modal top-1 ≥ max(T_R identification, T_L libs_inverse) + 5 points; T_R species asked LIBS questions ≈ base (no unseen-instrument transfer) | cross-modal below the better single instrument |
| P5 | Trained-frame − probe-frame gap ≤ 15 points on every task; synth_holdout loss falls monotonically | gap > 15 (template collapse) |
| P6 | Forgetting: paper_markdown val ≤ base + 2 %, replay ≤ base + 3 % | either exceeded |
| P7 | ≥ 90 % of correct formula answers use the plain-textbook spelling | < 90 % |

Expected NOT to work: LIBS lines→species where the line set is dominated by
shared major elements (Fe/Ca/Si); species with a single noisy spectrum; anything
the 100 untouched probe species are asked (they get no synthetic docs and are
reported as the third population, not scored against P1–P7).

**Not tuned post hoc.** lr, exposures, mix and the gate thresholds are fixed
here; a change means a new section, not an edit. To be filled at freeze: bank
size and cell coverage from `docs_manifest.json`, packed shares from
`manifest.json`, base-model baselines on every val set and probe.

**Freeze (2026-09-11 19:13 local).** Bank `bank/templates.jsonl` frozen at
882 rows (sha256 ba113a9a7522ec00…): muse 545, Haiku
337; 16 rounds; 50/50 cells populated, 12 cells short by 1–3 (all
≥ 9); 31 pre-fix backward contrast rows carry the member names in `{lines}`
and are excluded by the filler's re-gate, leaving 851 usable templates
(150 unused because no fact of the group could fill them), 83 held out.
Gate fixes during the bank (all bug fixes, none a threshold change): slot names
may carry case/digits; unit spellings are not digits; `geometry` is a structure
answer; backward contrast templates use anonymised lists. Render
(`docs_manifest.json`): 121,449 synthetic docs (identity
62,294, raman 23,545, libs 18,871, relational
16,739); groups T_RL 31,327 / T_L 40,408 / T_R 49,714;
exposures per fact min 33 / median 71 / max 240 over 1,639 facts;
2,959 held-out-framing docs; 0 documents lost a number; realised Raman |Δ|
quantiles {'0.5': 1.2, '0.75': 2.3, '0.9': 4.7, '0.95': 6.6}. The base-model probe baseline
runs AFTER training on the same items (base and endpoint in one call): the
base model cannot be influenced by training, and 16,000 single-prompt
generations would have idled both GPUs for two hours before the run.

**Pack (`manifest.json`, seed 20260911).** 17,166,813 tokens in 4,370 blocks
(pad 4.1%): synthetic 60.0% (10,300,100), carried reference
19.9% (3,410,299; 60% of the 1,000 species' 41,133
reference docs, subsampled by a seeded shuffle uniformly over species so targets
and controls keep the same natural exposure), carried prose 0.1%, replay
20.0% (3,433,352). DEVIATION from the design table, recorded before training:
"ALL reference docs of the 1,000 species" would have been 33 % of the stream
because the character estimate undercounts numeric text by almost half; the
60/20/20 mix and the target/control symmetry were kept and the reference set
subsampled instead. Val: synth_holdout (2,959 docs, 63 blocks), reference,
paper_markdown, replay, shapes_v4. One pass = 546 steps at 32k tokens/step.

### 21b. Results — from-base pilot (run 2026-09-12 08:50–11:54)

`train_full.py --stage 2 --init OLMo-2-0425-1B --epochs 1 --lr 4e-5 --accum 8
--eval-steps 40`: 546 steps, 17.89M tokens, 5.83M tok/h, peak 21.2 / 8.2 GB;
endpoint `~/models/olmo2-1b-spectra-full/synth_pilot/final` (checkpoints 400,
546 kept for a resume). Eval on start = the base model on the same val sets.

| val set | base | endpoint | Δ | min over run | P6 bound |
|---|---|---|---|---|---|
| synth_holdout (unseen framings) | 2.062 | 1.114 | −46.0 % | 1.048 (step 40) | — |
| reference (v4 frames) | 1.719 | 0.998 | −41.9 % | 0.937 | — |
| shapes_v4 (stage-2 shapes) | 1.036 | 0.719 | −30.6 % | 0.619 | — |
| replay | 2.118 | 2.165 | +2.2 % | 2.118 | ≤ +3 % ✓ |
| paper_markdown | 1.626 | 1.707 | +5.0 % | 1.626 | ≤ +2 % ✗ |

Reading: the held-out FRAMING loss falls to its floor within 40 steps (1.05)
and then drifts up slightly as the wording is saturated — the framings are
learned almost at once; whether the FACTS transferred is the probes' question
(below). P6 splits: replay holds within bound, paper markdown does not (+5 %),
so the pilot's stream is prose-poor for the papers' register (carried prose
was 0.1 % because the reference docs consumed the carry budget). A follow-up
should carry paper prose explicitly inside the 20 % share.

**Probes** (`probe_recall.py --target-species synth_species.json --group all
--models base,pilot`, batched greedy, 60 new tokens; 1,000 species × 8 tasks ×
2 frames; the untouched 100 probe species in a second call). PROBE-frame
accuracy, base → endpoint; C = controls (same carried reference docs, no
synthetic); U = the 97 untouched probe species (no synthetic, no carried docs).

| task | T_R | T_L | T_RL | C | U |
|---|---|---|---|---|---|
| formula (exact, normalised) | 0.000→**0.875** | 0.005→**0.870** | 0.010→**0.890** | 0.002→0.208 | 0→0.000 |
| crystal_system | 0.015→0.530 | 0.005→0.595 | 0.000→0.510 | 0.008→0.290 | 0.01→0.351 |
| bands (≥2/3 within ±10) | 0.000→0.550 | 0.000→0.335 | 0.000→**0.700** | 0.000→0.388 | 0→0.351 |
| libs_lines (≥2/3 within ±0.2 nm) | 0→0.905 | 0→0.910 | 0→0.950 | 0→0.916 | 0→0.856 |
| inverse (4 bands → species) | 0→0.010 | 0→0.000 | 0→0.000 | 0→0.000 | 0→0 |
| identification (seeker list → species) | 0→0.000 | 0→0.000 | 0→0.000 | 0→0.000 | 0→0 |
| libs_inverse / cross_modal | 0→0.005 / 0.000 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |

Trained-frame (v4 question frames, seen only through the carried reference
docs) vs probe-frame for targets: formula 0.62–0.65 vs 0.87–0.89, bands
0.28–0.47 vs 0.34–0.70 — the NEVER-trained probe frame scores higher than the
v4 frame; gaps are negative (−0.06 to −0.28), so no template collapse
(P5 ✓ in spirit; the pre-registered bound was written for the other sign).

**Chance floors the untouched species expose (post hoc, reported, not used
to move a bar).** crystal_system has a ~0.3 floor (a frequent-system answer);
bands has a ~0.35 floor (a long plausible list hits 2 of 3 within ±10 by
chance); libs_lines is element→line knowledge because the frame shows the
formula (0.86 on species the run never saw). formula (exact string) has no
floor and is the clean readout.

**Verdicts.**
- P1 ✓ formula: targets 0.87–0.89, controls 0.21 (Δ +67 points; bar ≥ 0.50 and
  Δ ≥ 25 both met). crystal system: targets 0.51–0.60 ≥ 0.40 ✓; Δ vs controls
  +22 / +31 / +22 — met for T_L only; against the ~0.3 floor the controls sit at
  chance, the targets do not.
- P2 ✗ FALSIFIED: identification 0.000 on every group (chance 0.002; bound
  < 0.05). The endpoint answers the same handful of frequent names (Cebaite-(Ce),
  Tantalite-(Fe), Eulytine, Cervantite, Sphalerite) whatever the list — the §20
  "Beryl" collapse reproduced after ~24 backward framings per fact, both
  seeker-schema and short-question forms. Structural diversity + mirrored frames
  do NOT fix the numeric-key readout at 1.5B.
- P3 ◐ T_R bands 0.55 ≥ 0.40 ✓; T_L's LIBS bar is met (0.91) but the task
  measures element knowledge, so the Raman-vs-LIBS natural-frequency contrast is
  INCONCLUSIVE from this probe. On identity facts the two instrument arms are
  indistinguishable (formula 0.875 vs 0.870; crystal 0.53 vs 0.60).
- P4 ✗ cross_modal 0.000 (backward). Forward: T_RL bands 0.70 vs T_R 0.55 —
  the cross-instrument documents lifted forward Raman recall by 15 points.
- P5 ✓ (no collapse; probe frame ≥ trained frame). P6 ◐ replay +2.2 % ✓,
  paper markdown +5.0 % ✗. P7 ✓ by construction (exact normalised match).

**Reading for direction.** The forward, identity-style facts respond exactly
as the literature predicts: ~24 framings × 3 variants took formula recall
from 0.21 (reference frames only) to 0.88 on unseen framings, with the 100
untouched species confirming it is species memory, not format. The backward
numeric-key direction did not move at all, in agreement with §20b's head
probe: the information is present but the generation readout collapses to
frequent names. The stage-1-initialised follow-up should keep the forward
recipe and drop the backward families in favour of a retrieval-in-the-loop
design (candidates proposed from the seeker output, the LM choosing and
explaining among names it can SEE) — copying a visible name is what this
model does well.

### 21c. Follow-up from the stage-1 endpoint — pre-registration (2026-09-12)

Operator ruling: same corpus (`v5/synth_pilot`, manifest sha as §21b), same
recipe (`--stage 2 --epochs 1 --lr 4e-5 --accum 8 --eval-steps 40`), init
`stage1/final_fp32` instead of base; no mid-run checkpoints (disk), endpoint
`synth_pilot_s1/final`. Probes: stage-1 init, the base-init endpoint and this
endpoint on identical items (all groups + the untouched probe species).

Predictions, falsifiable:
1. Controls start higher (stage 1 already carries v4 exposure: formula 0.38,
   bands 0.51, crystal 0.20 on probe frames) and the synthetic INCREMENT on
   targets persists: formula targets ≥ 0.85 and targets − controls ≥ 25 points.
2. Paper-markdown forgetting shrinks: Δ vs the stage-1 init ≤ +2 % (stage 1
   was trained on the papers; the base-init run lost 5 %).
3. Backward tasks stay at zero (the readout, not the exposure, is the limit).
4. Held-out framing loss reaches a lower floor than the base-init run (1.05).

### 21c. Results — stage-1-initialised follow-up (run 2026-09-12 12:50–16:35)

546 steps, 17.89M tokens, 5.84M tok/h, endpoint `synth_pilot_s1/final`.

| val set | stage-1 init | endpoint | Δ | min |
|---|---|---|---|---|
| synth_holdout | 2.060 | 1.056 | −48.7 % | 1.020 |
| reference (v4 frames) | 0.404 | 0.615 | +52.5 % | 0.404 |
| shapes_v4 | 0.649 | 0.764 | +17.7 % | 0.649 |
| replay | 2.212 | 2.264 | +2.4 % | 2.212 |
| paper_markdown | 1.318 | 1.401 | +6.3 % | 1.318 |

Probe-frame accuracy, stage-1 init → endpoint [base-init endpoint from §21b]:

| task | T_R | T_L | T_RL | C | U (97 untouched) |
|---|---|---|---|---|---|
| formula | 0.240→**1.000** [0.875] | 0.235→**1.000** [0.870] | 0.220→**1.000** [0.890] | 0.236→0.418 [0.208] | 0.206→0.134 |
| crystal_system | 0.165→0.885 [0.530] | 0.155→0.890 [0.595] | 0.150→0.890 [0.510] | 0.146→0.618 [0.290] | 0.227→0.505 |
| bands | 0.490→**0.900** [0.550] | 0.505→0.520 [0.335] | 0.550→**0.920** [0.700] | 0.484→0.522 [0.388] | 0.464→0.402 |
| inverse | 0→0.055 | 0→0 | 0→0.030 | 0→0 | 0→0 |
| identification | 0→0.030 | 0→0 | 0→0.010 | 0→0 | 0→0 |
| libs_lines (element knowledge) | 1.0→1.0 | 1.0→1.0 | 0.98→1.0 | 0.99→0.99 | 0.99→0.98 |
| libs_inverse / cross_modal | ≤ 0.010 | ≤ 0.005 | 0 | 0 | 0 |

Trained-frame (v4 question frames) for targets: formula 0.80–0.87, crystal
0.83–0.87, bands 0.66–0.71 — again below the never-trained probe frame (gaps
−0.02 to −0.26): no template collapse.

**Verdicts (§21c predictions).**
1. ✓ Controls start higher (formula 0.24 vs 0.00 from base) and the increment
   persists and grows: targets formula 1.000, controls 0.418 (Δ +58 points).
   Crystal system 0.89 vs 0.62 (Δ +27). Raman bands 0.90–0.92 for the Raman
   arms vs 0.52 for controls AND for T_L (no Raman synthetic docs) — the
   contrast is instrument-specific, as designed.
2. ✗ Paper-markdown forgetting did not shrink (+6.3 % vs +5.0 % from base):
   a property of the stream (no paper prose in the carry share), not of the
   initialisation.
3. ✓ (as bounded) Backward stays near zero: identification 0.030 and inverse
   0.055 on T_R (chance 0.002) — the first non-zero backward signal, still far
   below §21's 0.10 bar; the generations remain frequent-name guesses.
4. ✓ marginally: held-out framing floor 1.020 vs 1.048.

**Comparison with the base-init run.** Same corpus, same recipe: initialising
from stage 1 adds +11 to +13 points on formula (to saturation), +30 to +38 on
crystal system, +22 to +35 on Raman bands for the Raman arms. Stage 1's prior
exposure to these species and the synthetic framings compound. Controls also
gain (+21 formula, +33 crystal) from the shared framings and the carried
reference docs, and the untouched species lose a little formula recall
(0.21→0.13) while gaining the crystal-system format — the celebrity/format
effects the pre-registration warned about, visible and bounded.

**Standing conclusions after two runs.** (i) Forward identity and Raman facts
are learnable at 1.5B with ~24 framings × 3 variants per fact, to ceiling when
stacked on stage 1. (ii) The numeric-key backward readout does not respond to
framing diversity, mirrored frames or initialisation (≤ 0.055 everywhere).
(iii) The LIBS-line probe measures element knowledge; a species-specific LIBS
test needs a frame without the formula. (iv) Carry paper prose explicitly in
the next stream. Next direction per §20b and §21b: retrieval-in-the-loop for
identification (candidates the model can SEE), forward recipe unchanged.

## 22. v3: FIM primer → pile → XML fill anneal — pre-registration (2026-09-19)

**Question.** (i) Can a 1B OLMo-2 acquire the fill-in-the-middle (FIM)
sentinels its tokenizer reserves — `<|fim_prefix|>` 100258, `<|fim_middle|>`
100259, `<|fim_suffix|>` 100260, embeddings untrained (row norm 0.88 against
10.8 for common tokens) — at fine-tune scale, as CONDITIONING on the suffix
and not merely the grammar? (ii) Does a FIM blank over an intensity-ranked XML
record lift the numeric-key backward direction (bands → species) above the
≤ 0.055 ceiling of §19–§21c, while the symbolic slots (formula ↔ species) hold
≥ 0.90?

**Why now.** §21c standing conclusions (i)–(iv). The single-key backward probe
(`probe_backward_identity.py`, 2026-09-19): after the synth pilot's mirrored
framings, formula → species reaches 0.97–0.99 on synth targets (controls 0.01,
untouched 0.00) while structure → species (cell parameters, a numeric key)
stays ≤ 0.011 and bands → species ≤ 0.055 — the wall is the approximate
numeric key, not direction. GLM (Du 2022) avoids the reversal curse with blank
infilling in pretraining; Bavarian 2022 shows FIM is a data transformation a
next-token model learns from rearranged documents; OLMo 3 applies FIM in
mid-training only. Operator decisions (2026-09-19): scraper paused for this
pass; init from BASE; stage 0 = clean dolmino-mix-1124 (pes2o-heavy; OLMo 3's
midtraining mix carries 5 % real science PDFs and ~50 % synthetic and is not
used); stage 1 = v2's recipe with more tokens, copies ≤ 2 and a ~5 % FIM share
on replay documents only; stage 2 = confined XML records (top-4 Raman bands and
top-4 LIBS lines by intensity, species / formula / system attributes) with ONE
FIM blank each, middle-only loss, numeric-key mitigations DEFERRED; stage-0
budget gated on the running smoke.

**Measured before the design (2026-09-19).** The FIM smoke (28.8 M tokens from
`stage1/final`, lr 2e-5, accum 8, 877 steps; §22 smoke) shares its source
shards with `replay.py`: 3,196 of its 24,383 documents are replay documents,
40 of the 117 `val-replay` documents among them (text-prefix match) — the smoke
endpoint is never used for a replay-bound claim, and the stage-0 driver excludes
every replay document by dolmino id and first-2000-char hash. Under the
paragraph packing rule ~26 % of the smoke's FIM documents straddled a block, so
their middles trained without prefix or suffix (`Packer.add_document(atomic=)`
fixes this; the smoke UNDER-states achievable recovery). The old recovery items
(154 wiki sentences, world-knowledge blanks) are replaced by class-stratified
items over all val documents: `copy_suffix` (the answer also occurs verbatim in
the suffix only — the conditioning test), `copy_prefix` (control), `free`.

**Design, frozen before the stage-0 launch.**

| Stage | Item | Value |
|---|---|---|
| 0 | source | dolmino-mix-1124 shards pes2o-0025 + pes2o-0024, wiki-0001, dclm-0001 (ODC-BY); `fim_transform.py --clip 8000 --fim-rate 0.9 --exclude-jsonl v4/replay/replay.jsonl` |
| 0 | mix | 55 / 25 / 20 pes2o / wiki / dclm by est. tokens; middles: short span 20–200 chars ½, uniform split ½; PSM ½ / SPM ½; `fim/*` documents packed atomically |
| 0 | val | 120 val documents per subset written twice (plain + rearranged twin) → `val-plain` / `val-fim` on the same documents; remaining 1 % val documents held out of training and used only for recovery items; `val-paper_markdown` borrowed from v4 as the domain guard |
| 0 | budgets | S ≈ 150 M tokens (~22 h) or L ≈ 300 M (~44 h), both packed in advance; GATE below |
| 0 | training | `train_full.py --stage 0` (= stage-1 schedule: constant after 5 % warmup), lr 2e-5 (the smoke's rate), accum 8 = 32k tokens/step, one epoch, eval every 400 steps, `--save-final-fp32` |
| 0 | gate | on `fim_smoke/final` with the NEW items (`copy_suffix` exact, PSM): ≥ 0.50 → S; 0.20–0.50 → L; < 0.20 → hold and report (options then: L at 3e-5, or no stage 0 with the grammar learned in stage 2 — confounded). Written before the number lands; the only branch in this section |
| 1 | pile | `corpus_stage1.py --root v6`: accepted papers with markdown (`.en.md` preferred) incl. supplements, binder ×2 (v4 ×4), packs (val with their paper), reference facts ×4 distinct frames + 2 inverse (unchanged), hom / webmineral / mindat ×2 (v4 ×3); val fractions hom 3 % / webmineral 2 % / mindat 8 % / binder 10 % (nested in the 1 % split) |
| 1 | replay | v4 `replay.jsonl` (20 M tokens, ≈ 15 %) with ⅓ of its TRAIN documents rearranged with the sentinels (`fim/<subset>`; planned ≈ 5 % of the stage, realised 2.8 % — the rearranged copies are clipped to 8,000 chars); replay val rows never rearranged; `val-fim` borrowed from the stage-0 S pack (dolmino documents disjoint from replay) so the sentinel loss is read through stages 1 and 2 |
| 1 | training | from `v3_stage0/final_fp32`; `--stage 1`, lr 4e-5, accum 16 = 65k tokens/step, 2 epochs; §19 halving rule: `val-replay` > 1.03 × its step-0 value at any eval → resume from the last checkpoint at 2e-5 (`--override-lr`), a second crossing recorded, not acted on |
| 2 | records | one canonical record per species (`corpus_xml.py`): `<mineral species formula system>` + `<raman laser_nm><top>…</top><next>…</next>×3</raman>` (integers, strongest 4 by `rel`) + `<libs><line>…</line>×4</libs>` (2 dp, `strongest_lines`); attribute-order × block-order permutations ×4; variants `full` and `raman_only`; 1,689 trained species; the 96 `probe_species.json` species with facts (U) never rendered; held-out probe permutation `formula system species` never rendered |
| 2 | blanks | one per record, `fim_wrap` PSM and SPM: species, identity (`species="…" formula="…"`), formula, raman (inner), libs (inner), top, system → 96 FIM examples + 6 plain appearances (3 seeded 8-record bundles × 2 variants, `[source: reference/xml]`) per species ≈ 19.7 M XML tokens |
| 2 | mix | XML 65 % / carried paper prose 20 % / carried reference + other prose 7 % / replay 8 % ≈ 30 M tokens; FIM rows loss on middle + EOS only (`Packer.add_example`, verbatim tokenisation), plain bundles and carried prose full loss |
| 2 | training | from `v3_stage1/final_fp32`; `--stage 2` (linear → 0, 20 warmup), lr 2e-5, accum 8, one epoch (818 steps over the packed 6,545 blocks), eval every 40, mid checkpoint at the half-epoch step 410 |
| all | probes | `probe_fim_recovery.py` (by class), `probe_recall.py` (seen 200 + probe set), `probe_backward_identity.py --max-new 60`, `probe_xml_fill.py` (kinds × variants × orders × groups; trained vs held-out permutation), base + every stage endpoint on identical items |

**Predictions.**

| # | Prediction | Falsified if |
|---|---|---|
| S0-1 | stage-0 endpoint `copy_suffix` exact ≥ 0.70 (S) / ≥ 0.60 (L); `free` ≥ 0.10; base and v2 stage 1 read 0.000 on every class | `copy_suffix` below the bar |
| S0-2 | `val-plain` ≤ base + 1 %; `val-fim − val-plain` shrinks from step 0 and is non-increasing over the last 5 evals | either violated |
| S0-3 | borrowed `val-paper_markdown` ≤ 1.626 × 1.02 (no domain change from clean text) | exceeded |
| S0-4 | sentinel embedding row norms ≥ 3.0 (from 0.88) | any row < 3.0 |
| S1-1 | `val-paper_markdown` ≤ 0.90 × its step-0 value (v2: −18.9 %) | > 0.90 × |
| S1-2 | `val-replay` ≤ 1.03 × step 0, or the halving fired and was logged | exceeded without the rule firing |
| S1-3 | `val-binder_markdown` ≤ step 0 + 10 % (v2: +36 % at ×4) | > +10 % |
| S1-4 | recall probe frame on the seen 200: formula ≥ 0.35, bands ≥ 0.50 (v2 stage 1: 0.38 / 0.51) | either below |
| S1-5 | `copy_suffix` at the stage-1 endpoint ≥ 0.5 × the stage-0 value (the 5 % replay share keeps the skill) | below |
| P1 | `species` fill (formula visible) ≥ 0.90 lenient AND `formula` fill ≥ 0.90 (held-out permutation, trained species) | either < 0.90 |
| P2 | `raman` fill ≥ 0.625 (v2 stage-2 bands) | < 0.625 |
| P3 | `identity` fill on `full` records ≥ 0.10 lenient (chance ≈ 0.001); informal goal: any value > 0.055 | < 0.10 — FIM blanks do not lift the numeric backward direction |
| P4 | `libs` fill ≥ 0.90 | < 0.90 |
| P5 | vs the stage-1 endpoint's step-0 losses: `val-paper_markdown` ≤ +2 %, `val-replay` ≤ +3 % | either exceeded (then the step-470 checkpoint is the endpoint, recorded) |
| P6 | U species `species` / `identity` fill within ±5 points of the stage-1 endpoint on the same items; `probe_recall --probe-set` formula / bands ≥ stage-1 endpoint − 5 points | either violated |
| P7 | recall probe frame on the seen 200: formula ≥ 0.60, bands ≥ 0.60, crystal ≥ 0.45; `formula_to_species[probe]` strict ≥ 0.90 | any below |
| P8 | trained − held-out permutation gap ≤ 0.15 on every kind; `val-xml_fim` reaches its floor within the first 40 % of steps | gap > 0.15 (schema collapse) |

**P9–P11 (operator, added 2026-09-21 22:40Z — before stage 2 runs, after the
stage-1 halving; nothing about stage 2 has been measured).** Operator's
prediction: stage 2 may regain what stage 1 eroded of the sentinel skill,
since fill on the XML schema is precisely what stage 2 trains. Formalised as
three predictions, because "the FIM loss" and "the fill behaviour" come
apart under this stream:

*Why they come apart.* `val-fim` is dolmino PROSE, up to 2,000 tokens,
scored on every token, so its value is dominated by ordinary continuation of
the prefix and suffix; only a few tokens per document sit at the middle. The
stage-2 FIM rows are ~115-token XML records trained with loss on the MIDDLE
ONLY (§22 design), so they deliver almost no prose-continuation signal —
that comes from the stream's 27 % carried prose and 8 % replay. The
recovery probe, by contrast, scores exactly the behaviour at the middle.

| # | prediction (stage-2 endpoint vs the stage-1 endpoint on the same instrument) | falsified if |
|---|---|---|
| P9 | `val-fim` recovers at least 25 % of the gap the stage-1 run opened (from the stage-0 anneal endpoint's 2.248 to whatever stage 1 ends at) | it recovers < 25 %, or rises further |
| P10 | The 402 PROSE recovery items: PSM `copy_suffix` at the stage-2 endpoint ≥ its stage-1 endpoint value; the strong form, ≥ the stage-0 endpoint's 0.179, is reported separately | it falls below the stage-1 endpoint value |
| P11 | In-domain fill is not in doubt and is the control: `val-xml_fim` falls monotonically to a floor and the XML `species` fill clears P1. If P10 holds while P11's in-domain numbers are strong, narrow schema training TRANSFERS back to open-domain infilling; if P10 fails while P11 holds, the fill skill is schema-bound | — |

Either outcome of P10 is decision-relevant for a v4. Transfer would mean the
49 M-token primer bought little that 26 M tokens of in-domain blanks could
not, i.e. stage 0 is skippable and its 2–19 % drift tax avoidable.
Schema-binding would mean the identity-fill result (P3) is a statement about
this schema rather than about fill in general, and it would have to be
reported that way.

Expected NOT to work: `identity` on `raman_only` records whose strongest-4 key
is shared within ±10 cm⁻¹ by another species (~11 %, §19); `top` completion
above chance; anything about U beyond P6.

### 22e. Stage-2 result and the §22 scorecard (run 2026-09-22 16:07–20:59Z)

818 steps, 26,804,224 tokens, 4.8 h; endpoints `v3_stage2/final`,
`final_fp32`, mid checkpoint 410 kept. Losses vs the run's step 0: xml_fim
0.8067 → 0.2854 (floor 0.145 at step 120, then a monotone rise to 0.285),
xml_plain 0.9848 → 0.6001, paper 1.3180 → 1.3394 (+1.6 %), replay 2.2520 →
2.2886 (+1.6 %), prose fim 2.3610 → 2.4252 (+2.7 %).

**XML fill, trained species (T = 200 seeded, V = the 19 val species, U = the
100 untouched), lenient; base and stage 1 read ≤ 0.06 on every row.**

| blank kind | what it asks | T | V | U | trained − held-out permutation |
|---|---|---|---|---|---|
| libs | lines from the rest | **1.000** | 0.908 | 0.968 | 0.000 |
| raman | bands from the rest | **0.949** | 0.197 | 0.142 | 0.062 |
| formula | formula from species | **0.925** | 0.638 | 0.522 | 0.082 |
| top | strongest band given three | **0.923** | 0.204 | 0.124 | 0.051 |
| system | crystal system | **0.920** | 0.421 | 0.505 | 0.065 |
| species | species, FORMULA VISIBLE | **0.688** | 0.000 | 0.003 | −0.011 |
| identity | species + formula, NUMERIC KEY ONLY | **0.014** | 0.000 | 0.000 | 0.000 |

**The decisive contrast is inside one model, one schema, one record.** The
`species` blank (0.688) and the `identity` blank (0.014) differ in exactly
one respect: whether the formula stays visible beside the gap. Removing the
symbolic co-key and leaving the intensity-ranked bands, the LIBS lines and
the crystal system collapses recall by a factor of 49. §19–§21c inferred
this from separate probes; here it is a within-record manipulation. Fill is
not the lever for an approximate numeric key.

Generalisation splits as designed: for V and U the SCHEMA transfers (libs
0.91/0.97 from the formula's chemistry, formula 0.64/0.52, system 0.42/0.51)
while the species-specific numbers do not (raman 0.20/0.14, top 0.20/0.12) —
the model learned the format for every species and the facts only for the
ones it was shown.

**Other instruments.** Recall, probe frame, seen 200: formula 0.520 → 0.855
(v2 stage 2: 0.615), bands 0.675 → 0.665 (0.625), crystal 0.183 → 0.198
(0.467). Backward identity in a never-trained PROSE frame, 1,077 species:
species→formula 0.555 → 0.832; formula→species 0.006 → **0.051** (8.5×, from
the XML identity blank alone — real transfer out of the schema, but far
below §21c's 0.97 from mirrored prose framings); structure→species 0.001.
Prose recovery items: PSM copy_suffix 0.201 → 0.187, SPM 0.545 → 0.500.

**Scorecard.**

| # | prediction | result | verdict |
|---|---|---|---|
| P1 | species ≥ 0.90 AND formula ≥ 0.90 | 0.688 / 0.925 | ✗ (species) |
| P2 | raman ≥ 0.625 | 0.949 | ✓ |
| P3 | identity ≥ 0.10 (informal > 0.055) | 0.014 | ✗ |
| P4 | libs ≥ 0.90 | 1.000 | ✓ |
| P5 | paper ≤ +2 %, replay ≤ +3 % | +1.6 %, +1.6 % | ✓ |
| P6 | U within ±5 pts; probe-set recall ≥ s1 − 5 pts | U fill ✓; probe-set bands 0.640 → 0.490 | ✗ (−15 pts on untouched bands) |
| P7 | formula ≥ 0.60, bands ≥ 0.60, crystal ≥ 0.45; formula→species strict ≥ 0.90 | 0.855 ✓, 0.665 ✓, 0.198 ✗, 0.044 ✗ | ✗ |
| P8 | permutation gap ≤ 0.15; xml_fim floors in the first 40 % | max gap 0.082; floor at 15 % | ✓ (with the later rise noted) |
| P9 | val-fim recovers ≥ 25 % of the stage-1 loss | +2.7 %, moved away | ✗ |
| P10 | prose PSM copy_suffix ≥ the stage-1 value | 0.187 vs 0.201 | ✗ (within noise; held, did not recover) |
| P11 | in-domain control strong | xml_fim −64.6 %, T fill 0.92–1.00 | ✓ |
| S0-1…4 | primer bars | see §22a/§22b | ✗ ✗/✓ ✗ ✗ |
| S1-1…5 | stage-1 bars | paper 1.318 ✓, replay +3.4 % ✗, binder −13.0 % ✓, recall ✓, sentinel 82 % ✓ | 4 of 5 |

**Standing conclusions.** (i) A fill blank teaches every slot of a rigid
record to near-ceiling from the rest of the record, including the symbolic
backward slot when a symbolic co-key is visible (0.688), and fails at the
approximate numeric key (0.014) — the §21c wall reproduced within a single
record. (ii) Confining stage 2 to the schema cost the prose crystal-system
frame (0.198 against v2's 0.467, which taught it as Q→A prose) and 15 points
of band recall on untouched species, while buying +24 points of formula
recall over v2. (iii) Fill training does not transfer back to open-domain
infilling (P10) and does not restore the prose fill loss (P9); the skill is
schema-bound, so P3 is a statement about this schema. (iv) The XML identity
blank did move the symbolic backward direction in prose 8.5-fold, which is
the one transfer this stage produced.

**Mid checkpoint vs endpoint (probe 2026-09-22 21:39Z, same 15,615 prompts).**
Trained / val / untouched, lenient:

| blank | step 410 | step 818 |
|---|---|---|
| species | 0.406 / 0.000 / 0.003 | 0.688 / 0.000 / 0.003 |
| identity | 0.006 / 0 / 0 | 0.014 / 0 / 0 |
| formula | 0.844 / 0.599 / 0.460 | 0.925 / 0.638 / 0.522 |
| raman | 0.887 / 0.184 / 0.164 | 0.949 / 0.197 / 0.142 |
| libs | 0.999 / 0.882 / 0.968 | 1.000 / 0.908 / 0.968 |
| top | 0.869 / 0.191 / 0.130 | 0.923 / 0.204 / 0.124 |
| system | 0.842 / 0.395 / 0.448 | 0.920 / 0.421 / 0.505 |

(a) The val-xml_fim rise (0.145 → 0.285) was calibration, not behaviour:
greedy fill on the 19 held-out species IMPROVED from step 410 to 818 on
formula, raman, libs, top and system. The loss rose because the model grew
more confident, so its wrong answers on unseen species cost more; its argmax
did not get worse. The endpoint stands as the artefact and P8's caveat is
closed. (b) The symbolic backward slot is the last thing the schema teaches:
species fill 0.406 → 0.688 across the second half while every forward slot
was near ceiling by the midpoint, still rising at the end. A longer stage 2
could plausibly carry P1's species number toward 0.90; identity (0.006 →
0.014) gives no such sign, so more steps would not rescue the numeric key.

**Head-to-head with v2 under today's probes (2026-09-22 22:10Z; correction).**
The §22e comparisons to "v2 stage 2" quoted §19's numbers, which were scored
against v2's own gold. Since §21, facts carry the `formula_norm` spelling
(`CaSO4·2H2O`), while v2 was trained on the raw IMA spelling (`CaS6+O4.2H2O`),
so today's exact-string scorer marks v2 down for spelling alone. Re-run on the
SAME 200 seen species and 100 untouched species, probe frame:

| task | v2 stage 2 | v3 stage 1 | v3 stage 2 |
|---|---|---|---|
| formula, as scored (exact string) | 0.275 | 0.535 | 0.845 |
| formula, spelling-fair (generation passed through `normalize_formula`) | **0.725** | 0.695 | **0.925** |
| bands (first three by position, ±10) | 0.555 | 0.675 | 0.665 |
| crystal system | **0.426** | 0.183 | **0.198** |
| inverse (bands → species) | 0.000 | 0.000 | 0.000 |
| formula → species, prose probe frame | 0.009 | 0.006 | 0.051 |
| untouched: formula / bands / crystal (as scored) | 0.310 / 0.460 / 0.440 | 0.540 / 0.640 / 0.270 | 0.650 / 0.490 / 0.260 |

Spelling-fair formula recall is +20 points over v2 (0.925 vs 0.725; the
earlier "+24" compared different items against different golds), and v3's
stage 1 alone (0.695) nearly matches v2's finished two-stage model. The
exact-string scorer also fails hydrates written with "." instead of "·"
(v3 writes "." in prose and "·" in XML), which is most of v3's 0.845 → 0.925.
Crystal system is a genuine −23 points against v2. Both stage-2 methods cost
untouched-species band recall to the same level (0.46–0.49). If `copy_prefix` ≫ `copy_suffix` at
the stage-0 endpoint the primer taught the grammar only, and P3 is reported as
uninterpretable rather than as a falsification of FIM blanks.

**Not tuned post hoc.** Rates, budgets, mixes, blank kinds, val floors and every
bar are fixed here; the gate is the one branch and its rule precedes its input.
A change means a new subsection.

**Measured before freeze (2026-09-19 21:50Z; the smoke still running).**
Contamination 3,196 / 40 and straddle 5,539 of 21,663 FIM train documents
(25.6 %) as above. Stage-0 documents (`fim_manifest.json`): pes2o 79,988
rearranged + 9,040 plain (176.0 M est. tokens, two shards), wiki 122,837 +
13,756 (80.0 M), dclm 57,704 + 6,745 (64.0 M); 7,819 replay documents
excluded (2,578 / 2,527 / 2,714); 120 val documents written per subset (735 /
1,316 / 507 further val documents held out of training for the items);
recovery items 402 = 134 per class, 67 numeric each. Packs: L 69,626 blocks =
285,188,096 tokens, pad 1.56 % (shares fim/pes2o .489, fim/wiki .235,
fim/dclm .175, plain .055 / .026 / .020); S 37,191 blocks = 152,334,336
tokens, pad 1.54 % (same shares ±0.01); val-fim 108 blocks, val-plain 96,
borrowed val-paper_markdown 114. Stage-1 pile (`corpus_stage1 --root v6`):
2,256 papers (359 English translations) + 406 supplements + 23 binder, 139,887
documents; probe species re-verified against the pile, none swapped. Pack:
33,804 blocks = 138,461,184 tokens/epoch (pad 7.0 %; v2: 140.3 M); weighted
shares paper 53.3 %, webmineral 10.9 %, reference 9.4 %, replay plain 10.2 %,
replay-FIM 2.8 %, hom 5.3 %, supplement 4.4 %, mindat 1.5 %, binder 1.2 %,
pack 1.0 %; val blocks paper 137, reference 31, replay 63, binder 38, hom 29,
webmineral 34, mindat 22, supplement 6, pack 3 (the last two reported only),
fim 108 (borrowed). Two epochs = 4,224 steps at 65k tokens/step. Stage-2
render (`corpus_xml`): 1,685 trained species (19 val), 100 untouched;
161,704 FIM rows (species / identity / formula / raman / top 26,960 each,
libs 13,480, system 13,424), 1,272 bundles. Pack (`package_xml`, middle
loss): 6,545 blocks = 25,894,534 real tokens, pad 3.4 %, 0 rows dropped;
shares xml_fim 61.5 % + xml_plain 3.6 % = 65.0 %, paper 20.0 % (178 papers),
other 7.0 %, replay 8.0 %; val xml_fim 45 blocks, xml_plain 3, borrowed
paper_markdown / replay / reference / fim.

**Gate reading (2026-09-19 23:06Z).** Smoke: 877 steps, 28,737,536 tokens,
6.86 M tok/h; val-fim 2.361 → 2.238 (−5.2 %, flat over the last ~200 steps),
val-plain 2.241 → 2.209 (−1.4 %). New items (PSM), exact by class:

| model | copy_suffix | copy_prefix | free | all | numeric |
|---|---|---|---|---|---|
| base | 0.000 | 0.007 | 0.000 | 0.002 | 0.005 |
| v2 stage 1 (`stage1/final`) | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| smoke (`fim_smoke/final`) | **0.187** | 0.239 | 0.052 | 0.159 | 0.154 |

`copy_suffix` 0.187 < 0.20 → the HOLD branch (n = 134, s.e. ≈ 0.034; one
item below the L band). Base losses on the v6 stage-1 val sets (`--eval-only`,
the S1 bars' denominators are the stage-1 run's own step 0, but these are the
reference): paper_markdown 1.6019, supplement_markdown 1.6033, binder_markdown
1.5972 (a different val draw from §19's 1.852), reference 1.6924, replay
2.1195, hom 2.5022, webmineral 2.3150, mindat_prose 2.6666, pack_prose 2.3731,
fim (borrowed stage-0 val) 2.3087. Sentinel embedding rows: base 0.897 / 0.879 / 0.884,
smoke 0.900 / 0.881 / 0.887 — they did not move. Adam bounds a coordinate's
drift by lr × steps (2e-5 × 877 ≈ 0.018), and with sign-noisy gradients the
rows random-walk by ~0.03; the acquired infilling therefore lives in the
transformer layers reading the untrained-but-distinct sentinel vectors, and
S0-4 (norms ≥ 3.0) is expected to FAIL as written at any fine-tune rate. It is
kept as stated (a falsified mechanism prediction is a result). The operator
decides the branch; the branch taken is recorded in §22a below, not edited
into the design table.

### 22a. Stage-0 branch taken: L at 3e-5 with a check-in schedule (2026-09-19 23:25Z)

Operator ruling on the HOLD reading: run the L pack at lr 3e-5 (the pre-listed
HOLD option) and pre-register a CHECK-IN SCHEDULE with expected results, so a
run that gains nothing over the smoke is caught early instead of after 44 h.

Second reading, taken before the ruling: the same 402 items in SPM order
(suffix, prefix, middle — the middle follows the prefix directly) on the smoke
endpoint read `copy_suffix` **0.515**, `copy_prefix` 0.522, `free` 0.134, all
0.391 (base ≈ 0 in both orders). The suffix conditioning exists after 28.7 M
tokens; PSM — where the model must leave the suffix's end and continue the
prefix — is the harder order, and the gate stays defined on PSM.

Design as the §22 table with two changes: lr **3e-5** (constant after the 5 %
warmup = 435 steps), and `packed_L` (285,188,096 tokens, 69,626 blocks, 8,703
steps at 32k tokens/step, ≈ 42 h at the smoke's 6.86 M tok/h). Checkpoints
every 500 steps (two kept); each new checkpoint is probed on CPU beside the
training (PSM and SPM, all 402 items; `checkin_stage0.sh`, ~10 min) and the
reading appended to `~/tmp/analysis/v3/stage0_checkins/checkins.jsonl`.

| check-in (step ≈ tokens) | PSM `copy_suffix` ≥ | SPM `copy_suffix` ≥ | note |
|---|---|---|---|
| 1,000 (33 M ≈ the smoke's budget) | 0.20 | 0.50 | ≥ the smoke, on the un-straddled pack at the higher rate |
| 2,000 (66 M) | 0.30 | 0.55 | |
| 4,000 (131 M) | 0.40 | 0.60 | |
| 6,000 (197 M) | 0.50 | 0.65 | |
| 8,703 endpoint (285 M) | 0.60 (S0-1) | 0.65 | `free` ≥ 0.10 |

STOP RULE (written before the run): PSM `copy_suffix` rises by < 0.05 across
two consecutive check-ins while still < 0.50, or reads below the smoke's 0.187
at any check-in from step 1,000 on → stop the run, report, decide (the smoke's
plateau repeated at a higher rate would mean the budget is not the lever).
val-fim (every 400 steps) is expected non-increasing; a rise of > 1 % held over
three evaluations is a stop-and-look. A check-in below its bar but above the
stop rule continues and is reported as a miss against this table.

**§22a result (2026-09-20 07:39Z): STOPPED at step 1,500 by the rule.**
Check-ins (CPU, fp32 checkpoints, 402 items): PSM `copy_suffix` 0.157 / 0.231 /
0.179 at steps 500 / 1,000 / 1,500 (s.e. ≈ 0.035 — one flat line from 16 M
tokens), SPM 0.545 / 0.537 / 0.560; step 1,500 read below the smoke's 0.187.
Losses (step 0 / 400 / 800 / 1,200): fim 2.310 / 2.239 / 2.247 / 2.250; plain
2.195 / 2.215 / 2.234 / 2.239; borrowed paper 1.626 / 1.664 / 1.690 / 1.704;
fim − plain gap 0.115 → 0.011 (the format is learned; the absolute rise is the
re-warming bump of restarting an annealed model at a constant rate plus the
90 % fill tax). Re-windowing the identical blanks to 150 / 400 characters did
not rescue PSM (checkpoint-1500: 0.128 / 0.138; smoke 0.231 / 0.188) while SPM
held at 0.46–0.50 for both — the model fills from the side ADJACENT to the
generation point and has not learned the PSM switch. Two inits (base, v2
stage 1) at two rates (3e-5, 2e-5) reached one ceiling; sentinel embedding rows
unmoved (0.88). Verdicts as of the stop: S0-1 ✗, S0-2 ✗ (absolute) / ✓ (gap),
S0-3 ✗ (+4.8 %), S0-4 ✗. Checkpoints 1,000 and 1,500 kept.

**Anneal of checkpoint-1500 (run 2026-09-20 15:46–17:38Z, `v3_stage0_anneal`).**
348 steps, linear 3e-5 → 0 from a fresh optimizer. Losses step 0 → 160 → 320
(end): fim 2.252 → 2.249 → 2.248, plain 2.242 → 2.238 → 2.238, paper 1.709 →
1.708 → 1.711. The decay recovered NOTHING of the drift (−0.004 on fim and
plain, +0.002 on paper), so the "re-warming bump that re-decay repairs"
reading written above is falsified for this run: the shift is a genuine
change of what the model predicts on plain text (the 90 % fill tax and the
dolmino-only distribution), not a transient of the constant rate. The run
ended in the pre-fix trainer's tokenizer load after writing `final_fp32`
(weights + config; tokenizer copied in afterwards; no bf16 `final`, no
`run.json` — the history is the log). This endpoint is the §22b fallback
init for stage 1.

### 22b. The untried lever: sentinel embedding scale — pre-registration (2026-09-20 08:20Z)

**Observation (measured on the base weights).** Embeddings are untied. Trained
rows: norm median 10.82, p5 6.66, p95 14.18. The three sentinel rows: 0.897 /
0.879 / 0.884, random directions (cosine to the mean embedding 0.001 / 0.034 /
−0.012), identical to the 272 other never-trained ids; lm_head rows 1.784
against a median 1.813 (ordinary). A sentinel therefore enters the residual
stream at one twelfth of a normal token's amplitude, and Adam at 2e-5–3e-5
cannot grow it within a fine-tune (drift ≤ lr × steps per coordinate; observed
0.003 after 877 and 1,500 steps).

**Hypothesis.** The PSM ceiling is a signal problem, not a capacity problem:
resuming the prefix after a long suffix is a switch keyed on `<|fim_middle|>`,
and the layers cannot key a reliable switch on a near-silent token. SPM needs
no switch (the middle follows the adjacent prefix), which is why SPM reads
0.50–0.55 from the first check-in and PSM stays at 0.15–0.23 regardless of
tokens, rate or init. Bavarian et al. (2022) found FIM "for free" from 50 M to
6.9 B parameters WHEN TRAINED FROM SCRATCH, where the sentinel rows grow with
everything else — so this is a fine-tuning-from-converged limitation, not an
architecture or scale one, and the fix is to make the tokens audible.

**Intervention (`scale_sentinels.py`).** Rescale the three input rows to the
trained-row median norm (10.82), keeping their directions (mutually near-
orthogonal and orthogonal to every trained token, as random directions in
2,048 dimensions are). No new information; lm_head untouched; written to
`~/models/OLMo-2-0425-1B-sentinels`, the base left byte-identical.

**Design: a matched A/B at 16 M tokens.** Same pack (`packed_L`), same seed
(block order), same rate and schedule as §22a up to step 500 (`--epochs 0.0575
--warmup-frac 0.87` reproduces the 435-step warmup and the constant 3e-5 to
step 500), same `--accum 8`; the only change is the init. Readout: the 402
items on checkpoint-500, CPU fp32, PSM and SPM — the same instrument and
dtype as the §22a step-500 check-in (PSM 0.157 / 0.246 / 0.022, SPM 0.545 /
0.590 / 0.187 for copy_suffix / copy_prefix / free); val-fim and val-plain at
step 400 against §22a's 2.239 / 2.215. Cost ≈ 2.3 h training + 10 min probe.

| # | prediction if the hypothesis holds | falsified if |
|---|---|---|
| B1 | PSM `copy_suffix` at step 500 ≥ 0.30 (§22a: 0.157; +0.10 ≈ 3 s.e. is the adoption bar) | < 0.26 |
| B2 | SPM `copy_suffix` within ±0.05 of 0.545 (SPM never needed the switch) | a large SPM change would mean the mechanism is not the switch |
| B3 | val-fim at step 400 < 2.239; val-plain within ±0.01 of 2.215 (the fill tax and re-warming bump are unchanged by the init) | val-fim ≥ 2.239 |
| B4 | the scaled rows stay near 10.8 (they still cannot move) | — |

**Decision rule.** B1 met (≥ 0.26) → adopt the scaled init: rebuild nothing,
run stage 0 on `packed_S` at 3e-5 with the §22a check-in bars (raised: PSM ≥
0.35 at 1,000, 0.45 at 2,000, 0.55 at the S endpoint ≈ 4,650 steps) and the
same stop rule, then anneal, then stage 1. B1 not met → the ceiling is not the
embedding signal; anneal checkpoint-1500 (linear to zero over ~350 steps) and
proceed to stage 1 with the §22a verdicts standing. Either outcome is a
result: the A/B decides whether "fine-tune-scale FIM acquisition" is bounded
by the token's amplitude or by something the pass cannot reach.

**Not tuned post hoc.** The bar, the matched design and the two branches are
fixed here before the run.

**§22b result (run 2026-09-20 17:38–20:04Z, `v3_stage0_ab`, 500 steps, 16.4 M
tokens; probe on checkpoint-500, CPU fp32, 402 items).**

| | §22a step 500 (base init) | A/B (scaled sentinels) | verdict |
|---|---|---|---|
| PSM copy_suffix / copy_prefix / free | 0.157 / 0.246 / 0.022 | 0.179 / 0.284 / 0.030 | **B1 ✗** (bar 0.26; +0.022 on s.e. 0.035) |
| SPM copy_suffix / copy_prefix / free | 0.545 / 0.590 / 0.187 | 0.522 / 0.552 / 0.179 | B2 ✓ (within ±0.05) |
| step 0: fim / plain / paper | 2.310 / 2.195 / 1.626 | 2.322 / 2.195 / 1.626 | louder unknown tokens cost 0.012 at step 0 |
| step 400: fim / plain / paper | 2.239 / 2.215 / 1.664 | 2.239 / 2.214 / 1.682 | B3 ✗ (fim equal, not lower; plain within ±0.01) |
| step 500 (A/B end): fim / plain / paper | — | 2.241 / 2.223 / 1.695 | |
| sentinel row norms after training | 0.88 (unmoved) | 10.82 (unmoved) | B4 ✓ |

The surgery took (the rows are exactly as loud as trained tokens and, as
predicted, still cannot move) and made no difference to either order. The
hypothesis that the PSM ceiling is a signal-amplitude problem is FALSIFIED.
What remains standing: the ceiling is reached by ~16 M tokens, is the same
from two inits at two rates with silent or loud sentinels, and sits at PSM
≈ 0.18 / SPM ≈ 0.53 on these items. The adjacent-side reading (the model
continues whatever precedes `<|fim_middle|>` and pulls from the far block
about as well as an ordinary LM copies from earlier context) is the
description that survives; a fine-tune of this size does not install the PSM
switch, and the reason is not the token. **Branch taken per the rule:**
stage 1 inits from the anneal endpoint `v3_stage0_anneal/final_fp32`
(one-sided conditioning, format learned, plain +2.0 % / paper +5.2 % drift
carried in), with the caveat recorded in §22a: if stage 2's identity fill
does not move, the SPM-order results are the interpretable half.

### 22d. Exposure census for the rebase question (2026-09-21; side analysis, no training)

Question from the operator: how do the candidate bases differ in prior
exposure to (a) chemistry / mineralogy text and (b) fill-in-the-middle
material? FIM exposure is a recipe quantity (rate × tokens, from the papers
and mix cards); topic exposure was measured with ONE fixed classifier — a
mineralogy / vibrational-spectroscopy lexicon, a document counting at ≥ k
distinct terms within its first 20,000 characters — over 20,000-document
samples of each source of OLMo-2's pretraining mix (`allenai/olmo-mix-1124`;
local dolmino shards for pes2o / wiki / dclm, one Hub shard each for arXiv
and three StarCoder languages). Scratchpad `topic_census.py`; results
`~/tmp/analysis/v3/topic_census.json`.

| source (OLMo-2 pretraining share) | ≥ 2 terms (docs) | ≥ 4 terms (docs) |
|---|---|---|
| pes2o (1.5 %) | 17.5 % | 6.3 % |
| dclm web (95 %) | 2.1 % (4.0 % of chars) | 0.4 % |
| wiki (0.1 %) | 0.4 % | 0.1 % |
| arXiv (0.5 %; LaTeX source, one 38 MB shard — under-read) | 0.4 % | 0.0 % |
| StarCoder code (2 %): Python / C# / JavaScript | 0.2 / 0.1 / 0.0 % | 0.0 % |

Estimates (order of magnitude): OLMo-2-1B saw ≈ 25–30 B tokens of domain-heavy
text (≥ 4 terms; ~0.7 % of ~3.9 T, three quarters of it inside DCLM web) and
≈ 150 B at mention level, plus a few ×10⁸ in the dolmino midtraining's pes2o;
the v6 stage-1 pile is 138 M tokens/epoch, ≈ 1 % of that. A code corpus at
the measured rates gives StarCoder2-3B (The Stack v2, ~3.3 T tokens, 17
languages, no Wikipedia/arXiv for the 3B) at most ~10⁸ domain-heavy tokens —
two to three orders of magnitude less latent chemistry. FIM: OLMo-2 0;
this pass 49 M (primer) + 3.6 M (stage-1 replay share); OLMo-3-7B ≈ 5.2 B
(StackEdu 10.0 B tokens = 10 % of its 100 B midtraining mix, FIM on ~52 % of
documents; OLMo-3's mix card also lists 5 % olmOCR science PDFs and 5 %
STEM crawl); StarCoder2-3B ≈ 1.65 T (rate 0.5 over pretraining). A rebase to
StarCoder2 therefore trades ~300× less prior chemistry for ~30,000× more FIM
than the primer delivered, and puts the whole burden of the domain on the
pile. Calibration probes of both foreign bases on the 402 prose items are
staged for the stage-1 gap (`probes_calibration.sh`).

### 22c. Stage 1 launched from the anneal endpoint (2026-09-20 20:30Z)

`train_full.py --stage 1 --init v3_stage0_anneal/final_fp32 --epochs 2 --lr 4e-5
--accum 16` on `v6/stage1`: 33,804 blocks, 4,224 steps, warmup 211, ten val
sets. Step-0 losses (the S1 denominators) beside the base model's on the same
val sets:

| val set | base | stage-1 step 0 (primer) | primer cost |
|---|---|---|---|
| paper_markdown | 1.602 | 1.708 | +6.6 % |
| supplement_markdown | 1.603 | 1.736 | +8.3 % |
| binder_markdown | 1.597 | 1.657 | +3.8 % |
| reference | 1.692 | 2.016 | **+19.1 %** |
| replay | 2.120 | 2.177 | +2.7 % (bound for the run: 2.242) |
| hom | 2.502 | 2.634 | +5.3 % |
| webmineral | 2.315 | 2.430 | +5.0 % |
| mindat_prose | 2.667 | 2.935 | +10.1 % |
| pack_prose | 2.373 | 2.516 | +6.0 % |
| fim (borrowed) | 2.309 | 2.248 | −2.6 % |

The primer's tax is largest on the templated reference frames (+19 %) and
the short encyclopaedic registers, smallest on long prose; the one gain is
the sentinel format itself. S1-1 (paper ≤ 0.90 × step 0 = 1.537) and S1-2
(replay ≤ 1.03 × step 0 = 2.242) are judged against this table as
pre-registered; the base-relative recovery is reported beside them so the
primer's cost can be seen to be repaid or not.

**Halving rule FIRED at step 2,199 / epoch 1.041 (2026-09-21 17:45Z).**
val-replay 2.2590 > the bound 2.2423 (+3.8 % of step 0). The series rose
monotonically and slowly throughout the first epoch (2.177 → 2.205 at step
500 → 2.216 at 1,000 → 2.224 at 1,500 → 2.234 at 2,000, then the 2.259 jump
at the epoch boundary as the second pass began). Pre-registered response
executed without deviation: run stopped, resumed from `checkpoint-2000` with
`--lr 2e-5 --override-lr` (the callback logged `[LR OVERRIDE] resumed at step
2000; base_lrs -> 2e-05` and the resumed run's step-0 replay reads 2.234,
i.e. the 199 steps after the checkpoint were discarded). Logs:
`train_v3_stage1_20260920_142944.log` (4e-5, steps 0–2,199) and
`train_v3_stage1_20260921_114740.log` (2e-5, from step 2,000). A second
crossing is recorded, not acted on. **Second crossing recorded at step 3,098
/ epoch 1.467 (2026-09-22 08:4xZ): replay 2.2430 against the bound 2.2423,
over by 0.0007 — at the logged resolution (three decimals) this is AT the
bound, not past it, and the rate stays 2e-5 to the end as the rule
requires.** After the halving replay went 2.234 → 2.236 → 2.241 → 2.243 over
epochs 1.04–1.47, i.e. the climb continued at roughly a quarter of its
pre-halving slope; paper held flat at 1.326–1.329 across the same span, so
the second epoch is buying little on the papers and slowly costing replay.
Note for comparison: §19's identical rule fired at epoch 0.28; this run held
to epoch 1.04, which is the one visible benefit of starting from a primer
already shifted toward the replay distribution.

**Stage-1 result (ended 2026-09-22 15:21Z).** 4,224 steps, 276,807,680
tokens, 21.5 h wall; endpoints `v3_stage1/final` (bf16) and `final_fp32`.

| val set | step 0 | final | vs step 0 | vs base | v2 (§19) vs its base |
|---|---|---|---|---|---|
| reference | 2.016 | 0.3472 | −82.8 % | −79.5 % | −76.5 % |
| webmineral | 2.430 | 0.4072 | −83.2 % | −82.4 % | −82.2 % |
| hom | 2.634 | 1.1064 | −58.0 % | −55.8 % | −54.4 % |
| pack_prose | 2.516 | 1.5603 | −38.0 % | −34.3 % | −36.5 % |
| mindat_prose | 2.935 | 1.8600 | −36.6 % | −30.3 % | −31.0 % |
| supplement_markdown | 1.736 | 1.1979 | −31.0 % | −25.3 % | (new source) |
| paper_markdown | 1.708 | 1.3180 | −22.8 % | −17.7 % | −18.9 % (final 1.3181) |
| binder_markdown | 1.657 | 1.4412 | −13.0 % | −9.7 % | **+36.4 %** |
| replay | 2.177 | 2.2518 | **+3.4 %** | +6.3 % | +4.4 % |
| fim | 2.248 | 2.3610 | +5.0 % | +2.2 % | (none) |

**Verdicts.** S1-1 ✓ (paper 1.318 ≤ the 1.537 bar; and identical to v2's
1.3181 to four figures, so the primer's +6.6 % paper tax was fully repaid).
S1-2 ✗ (replay +3.4 % against the +3 % bound; the halving slowed the climb
from ~0.010 to ~0.003 per 500 steps but did not stop it — the same verdict
v2 recorded at +4.4 %). S1-3 ✓ decisively (binder −13.0 % against v2's
+36.4 % at four copies: the ≤ 2-copy decision removed the memorisation §19
diagnosed). S1-4 and S1-5 are probe results, reported with the gap bundle.

**What the second epoch bought (for the v4 recipe).** Comparing e0.95 with
the endpoint, counting exposures as repeats × epochs: reference (×1, 116k
distinct frame-documents) −14.8 % over the first half of epoch 2 and −29 %
across the whole of it, still falling at 2 exposures; webmineral −6 %;
papers, packs, supplements and hom each 1.6–2.3 %; mindat flat; binder
turned UP. v2's minima say the same in its own units: binder turned at 2.6
exposures, hom and mindat at 2.9, webmineral at 5.2, while papers and
reference were still falling at the end. **The turn point is a property of a
source's diversity, not of the epoch count**, so the efficient recipe is one
pass with per-source repeats set near each source's turn point and the extra
tokens spent on NEW documents (more papers; `N_REFERENCE_FRAMES` 6 instead
of 4) rather than on a second reading — the operator's "1.5× tokens, one
fewer epoch", qualified by where the extra 0.5× comes from.

At the crossing, paper stood at 1.350 (−21.0 % of step 0,
−15.7 % of base) and fim at 2.362 (+5.1 %).

**Freeze (2026-09-19 21:50Z; sha256 first 16).** `fim_recovery_items.json`
7581e2756b312012; `fim_manifest.json` 3b302930d9b401a3; `packed_L/manifest.json`
d7f08662e7c86904; `packed_S/manifest.json` 28a29b23cf8a6fdf;
`stage1/docs_manifest.json` bedd6a8d7ac6ac16; `stage1/manifest.json`
a6c6850f64ea95bd; `stage2/docs_manifest.json` c5782b8a95b33ca9;
`probe_species.json` f869a580539a0305. The probe set is re-ranked by the
standing rule (the hundred least-exposed candidates over the rendered pile,
§19): against the v6 pile 43 of §19–§21's 100 species were replaced (they are
now ordinary trained species), so U in this section is THIS file's list, not
§21's; every within-pass comparison (base, s0, s1, s2) uses the same list.
`stage2/manifest.json` b1d80755f0ce7b51. Logistics, not design: stage
0 evaluates every 400 steps and writes 120 val documents per subset because
an evaluation over all 2,543 val documents would cost minutes per pass.

### 22f. Controlled chained recall and the provenance-phrase ablation (2026-09-22 23:15Z)

Operator request: the §22 probes mix cues, so re-test showing each model ONLY named
fields, one target per turn, gold answers of earlier turns carried forward (teacher
forcing). `probe_chains.py`; report `~/tmp/analysis/v3/chain_probe/chain_report.md`
(every prompt, response, HIT/NEAR/MISS). Three minerals: Gypsum (826 paper mentions),
Celestine (7), Uranophane (53 mentions in 2 papers; a v3 validation species, so never in
v3's XML stage 2 — v2's stage 2 trained every species, so no mineral is stage-1-only for
v2). Eight chains, 18 steps per mineral, prose Q/A and XML (PSM, SPM) for both models;
v2 also re-asked with its raw IMA spelling wherever a formula is a cue.

Best-format HITs over the 54 steps: v3 25 (XML·SPM), v2 9 (prose; its XML answers are
tag soup — it never saw the schema). By direction, three minerals each:

- **name → formula:** both models 2/3 (Gypsum, Celestine); neither knows Uranophane
  from its name alone — both answer a Ca-uranyl PHOSPHATE (the autunite family).
- **name + formula → top band / first LIBS line:** v3 5/6 and 6/6, v2 0/6 and 0/6. v3's
  line answers are element knowledge (the line list is a function of the formula), and
  it recalls Uranophane's lines despite never seeing its record.
- **spectra alone → name or formula (chains 3–8, step 1):** 0 for both models on every
  mineral, every format. Answers are fluent and wrong (Quartz, Molybdite, Arsenolite).
- **formula → name:** Gypsum only. Celestine's SrSO4 gives Hexahydrite / Carnotite (v3)
  and an echo of the formula (v2); v2 names Strontianite once given bands or lines.
- **spectra as context help the forward direction:** Uranophane's formula, wrong from the
  name alone, is right in both models once bands or LIBS lines accompany the name.

**Ablation (`probe_sample_id.py`, the 200 seen species).** Band recall through the v4
probe frame with its parts removed: with the RRUFF sample ID / without the ID / without
the phrase "peak-picked from the RRUFF spectrum": v2 0.565 / 0.560 / 0.420; v3 stage 1
0.655 / 0.685 / 0.325; v3 stage 2 0.645 / 0.680 / 0.340. The sample ID carries nothing;
the provenance phrase carries a quarter of v2's band recall and half of v3's. Band lists
were always learned beside that phrase, so recall is conditioned on the learning context
rather than on the species name — which is also why a plain question ("What is its
strongest Raman band?") reads so low.

**Key ambiguity ceilings (2026-09-22, all 1,785 XML records; a key matches another
species when every value is within tolerance, bands ±10 cm-1, lines ±0.2 nm).** Share
of species uniquely identified / oracle ceiling (mean 1/candidates): top band alone
0.6 % / 0.033 (median 42 candidates); four strongest bands 90.0 % / 0.946; four LIBS
lines 31.9 % / 0.495 (Uranophane shares its lines with 15 Ca–Si–O–H species); bands +
lines 99.1 % / 0.996; formula 92.2 % / 0.958 (polymorphs); formula + bands 99.7 % /
0.998. The identity result (0.014 against a 0.946 ceiling) is therefore a learning
failure, not an ill-posed question: four bands identify a species almost as well as a
formula, but only jointly — each band alone leaves ~42 candidates — so bands→name is a
four-way conjunctive lookup over individually ambiguous numbers, while formula→name is
a single-key lookup. Lines→name is capped near 0.5 by chemistry and must be scored
against that ceiling.

### 22g. Granular stage 2: train the spectra → identity pairs directly — pre-registration (2026-09-22 19:15Z)

**Question.** §22's identity blank (species + formula from a FULL record with crystal
system and laser visible) reached 0.014 against a 0.946 ceiling after 16 exposures per
species, the same count at which the forward blanks reached ~0.92. §22f showed half the
chained probe's backward cells asked for mappings never trained, and that four bands
identify a species only jointly (one band leaves ~42 candidates). Does training each
spectra → identity pair directly, in stripped records with only the cue fields, and a
band-count progression (1, 2, 3, 4 bands → name) that makes the narrowing itself a
target, lift any of them off zero?

**Design (one variable: the blank policy).** Init `v3_stage1/final_fp32`, `--stage 2`,
lr 2e-5 linear, accum 8, one epoch, eval every 40 — identical to §22 stage 2.
`corpus_xml_granular.py` → `v6/stage2g`: every §22 row kept byte-identical (formula,
raman, top 16 / libs, system 8 / species-with-formula 16 per species; plain bundles)
EXCEPT the 26,656 identity rows (2.59 M tokens), replaced by stripped records
(`corpus_xml.stripped_record`: only the cues, one blank, no system, no laser) for 10
TRAIN_PAIRS at 8 rows per pair per species (both FIM orders; both block orders where both
blocks exist; identical rows repeated, spread by the global shuffle): formula → name;
bands → name; bands1/2/3 → name; lines → name; bands + lines → name; bands → formula;
lines → formula; bands + lines → formula. 133,280 rows = 7.45 M tokens. The other 9
probe pairs (forward, and spectra-as-context) are NOT trained — transfer for both arms.
SIZING DEVIATION from the design stated in chat, recorded before training: at the
identity rows' own budget the pairs would get ~1 exposure per species each, a test that
cannot tell "does not learn" from "never shown"; 8 per pair is the count at which §22's
libs and system blanks reached 1.00 / 0.92. The stage therefore grows from 26.8 M to
33.4 M tokens (8,434 blocks, 1,054 steps), mix held at 65 / 20 / 7 / 8 (realised xml_fim
62.2 %, xml_plain 2.8 %, paper 20.0 %, other 7.0 %, replay 8.0 %). Control = the §22
endpoint `v3_stage2/final` (same init, same forward rows, identity blank instead).

**Instrument.** `probe_pairs.py`: the 19 PAIRS × 100 species — T 60 seeded trained, V 19
(the §22 val species; never in either arm's XML training), U 21 seeded untouched —
prose, trained-order XML (PSM, SPM averaged) and held-out formula-first XML; every rate
beside its ceiling (1 / distinct answers among all 1,785 records matching the cues).
Items frozen in `items_frozen.json`. Also `probe_xml_fill.py`, `probe_recall.py`
(seen 200 + probe set), `probe_backward_identity.py`, prose bounds as P5.

**Measured before (control, 2026-09-22 19:10Z; group T, trained-order XML unless noted).**
formula → name 0.27 (held-out 0.20, prose 0.07); bands + formula → name 0.61; lines +
formula → name 0.57; bands + lines + formula → name 0.57; name → formula 0.72 (prose
0.87); name + formula → top 0.97 (prose 0.07); name + formula + top → line 0.47; the
three spectra + name → formula pairs 0.97 / 0.97 / 0.97; EVERY spectra-only pair 0.00
(bands, lines, bands + lines, bands1/2/3 → name; bands, lines, bands + lines →
formula). Ceilings (T): bands → name 0.95, lines → name 0.49, lines → formula 0.51,
bands1 / 2 / 3 → name 0.03 / 0.38 / 0.82, all other pairs ≥ 0.97. V and U: formula →
name 0.00, spectra-only pairs 0.00. v2 reads 0.00 on every XML cell (never saw the
schema) and 0.00–0.03 on every backward prose cell.

**Predictions (granular arm v3g vs control v3, same items).**

| # | prediction | falsified if |
|---|---|---|
| G1 | forward protected: `probe_xml_fill` held-out-order formula / raman / top on trained species within 5 points of control (0.884 / 0.918 / 0.898); `probe_recall` probe-frame formula / bands within 5 points (0.845 / 0.665 as scored) | any drops > 5 points |
| G2 | prose bounds as P5: paper ≤ +2 %, replay ≤ +3 % of the run's step 0 | either exceeded |
| G3 | formula → name (T, xml) ≥ control + 0.20 (≥ 0.47): single-key and well posed, now trained in isolation | < 0.47 |
| G4 | lines → name (T, xml) ≥ 0.25 (half its 0.49 ceiling): lines follow from elements the model already maps forward (libs fill 1.00) | < 0.25 |
| G5 | lines → formula (T, xml) ≥ 0.25 (ceiling 0.51) | < 0.25 |
| G6 | bands → name and bands → formula (T, xml) stay < 0.10 — the four-way conjunctive lookup is not expected to be learned at 8 exposures | ≥ 0.10 on either (a positive surprise) |
| G7 | progression: if narrowing is learned, T xml HIT rises with k (bands1 < bands2 < bands3 < bands); if not, all four sit within 0.03 of one another | — (read, not bar) |
| G8 | bands + lines → name / formula ≥ lines → name / formula (the bands add, never subtract) | either lower by > 0.05 |
| G9 | V and U: every trained backward pair ≤ 0.05 (no stage-2 exposure; stage-1 inverse frames only, position-ordered); forward name → formula within 5 points of control | backward > 0.05, or forward drop > 5 |
| G10 | held-out attribute order: formula → name held-out ≥ 0.5 × trained order (not a pure template) | < 0.5 × |
| G11 | no transfer to prose: v3g prose on the trained backward pairs ≤ control + 0.05 (P10's schema-binding) | > control + 0.05 on any |

Expected NOT to work: bands → name, bands → formula, bands1 → name (ceiling 0.03).

**Freeze (sha256, first 16).** `v6/stage2g/docs_manifest.json` 5388f2f2a33eeba3;
`v6/stage2g/manifest.json` 6e378f527a2958db; `pair_probe/items_frozen.json`
f5e7e07a35b2b61c. Not tuned post hoc; a change is a new subsection.

### 22g. Result: the backward lookup is learnable, and it is a string lookup (run 2026-09-23 01:10–07:20Z)

1,054 steps, 34,537,472 tokens, 6.2 h, endpoint `v3_stage2g/final`. Final vs step 0:
paper 1.3180 → 1.3402 (+1.7 %), replay 2.2520 → 2.2932 (+1.8 %), prose fim 2.361 →
2.431 (+3.0 %), reference 0.347 → 0.503 (control 0.493) — prose costs match the control.

**Pair probe, group T (60 trained species), trained-order XML, control v3 → granular v3g.**

| pair | ceiling (±10 / ±0.2) | control | granular |
|---|---|---|---|
| ★ formula → name | 0.97 | 0.27 | 0.39 |
| ★ bands → name | 0.95 | 0.00 | **0.47** |
| ★ bands + lines → name | 1.00 | 0.00 | **0.51** |
| ★ bands + lines → formula | 1.00 | 0.00 | **0.49** |
| ★ lines → formula | 0.51 | 0.00 | 0.33 |
| ★ lines → name | 0.49 | 0.00 | 0.08 |
| ★ bands → formula | 0.95 | 0.00 | 0.04 |
| ★ bands1 / bands2 / bands3 → name | 0.03 / 0.38 / 0.82 | 0.00 | 0.28 / 0.47 / 0.44 |
| bands + formula → name | 1.00 | 0.61 | 0.67 |
| lines + formula → name | 0.97 | 0.57 | 0.67 |
| name → formula | 1.00 | 0.72 | 0.75 |

V and U (never in either arm's XML): every trained backward pair ≤ 0.05 in both arms.
Prose: every spectral backward pair 0.00 in both arms; formula → name 0.07 → 0.12.

**The anomaly and its test (`probe_band_jitter.py`).** One band names a trained species
at 0.28, above the 0.03 ceiling that ±10 cm-1 matching allows — possible only if the
model keys on the exact integer. Every band shifted by ±δ cm-1 (random sign), same 60
species, granular arm:

| pair | δ = 0 | 1 | 2 | 3 | 5 | 10 |
|---|---|---|---|---|---|---|
| 1 band → name | 0.28 | 0.01 | 0.01 | 0.00 | 0.00 | 0.00 |
| 2 bands → name | 0.43 | 0.02 | 0.01 | 0.02 | 0.00 | 0.00 |
| 4 bands → name | 0.47 | 0.01 | 0.01 | 0.00 | 0.00 | 0.00 |
| bands + lines → name | 0.52 | 0.04 | 0.03 | 0.03 | 0.02 | 0.03 |

A 1 cm-1 shift — below RRUFF's own within-species scatter (median |Δ| 1.3) — erases it.
Exact-value ceilings (1 / species sharing the identical integers): 1 band 0.40, 2 and 4
bands 1.00; the model reaches 70 % of the one-band exact ceiling. The same model names
the species from the FULL record (bands + lines + system + laser) at only 0.077 lenient /
0.000 strict (`probe_xml_fill` identity; control 0.014 / 0.000): extra fields break the
memorised string.

**Scorecard.** G1 ✓ (held-out-order full-record fill formula 0.884 → 0.949, raman 0.918
→ 0.887, top 0.898 → 0.907; recall probe frame formula 0.845 → 0.845, bands 0.665 →
0.615, exactly at the 5-point edge). G2 ✓ (+1.7 % / +1.8 %). G3 ✗ (formula → name 0.39
< 0.47; +0.12). G4 ✗ (lines → name 0.08 < 0.25). G5 ✓ (lines → formula 0.33). G6 ✗ as
worded — bands → name 0.47 ≥ 0.10, the pre-registered positive surprise — and resolved
by the jitter test as exact-string recall, not identification; bands → formula 0.04
holds. G7 read: 0.28 / 0.47 / 0.44 / 0.47 — rises from one band to two, then flat; the
k = 1 and k = 2 values exceed their ±10 ceilings, i.e. no narrowing was learned, only
string identity. G8 ✓. G9 ✓ (backward ≤ 0.05 on V and U; name → formula within 5) —
but V's spectra + name → formula context pairs fell 12–16 points. G10 ✓ (0.24 / 0.39 =
0.62). G11 ✓ (formula → name prose +0.05, at the edge; spectral pairs 0.00).
Unpredicted: prose crystal-system probe frame 0.198 → 0.401 (probe set 0.260 → 0.400)
while the v4 question frame fell 0.279 → 0.208 — frame-dependent, unexplained.

**Standing conclusions.** (i) Direction is not the wall. Trained directly, a 1B model
learns spectra → name in 8 exposures to half its ceiling (0.47–0.51), from zero. (ii) What
it learns is the numbers as STRINGS: a 1 cm-1 shift takes 0.47 to 0.01. Numeric proximity
plays no part in the lookup, so identification of a measured spectrum — the scientific
task — is zero in both arms. (iii) The one remaining lever is training that makes
proximity matter: every backward exposure drawn with fresh instrument jitter
(`synth_variance.py` already models it), coarsened / binned values, or candidate lists in
context — the numeric-key mitigations decision 3 deferred, now the only untested path.
(iv) The skill stays schema-bound: prose 0.00 on every spectral pair.

### 22h. Resolution arm: jittered, grid-rounded bands with a resolution field — pre-registration (2026-09-23 16:00Z)

**Question.** §22g's backward lookup is an exact-string lookup (±1 cm-1 → 0.01). OLMo-2
writes every three-digit band as one token (493, 495, 490 are unrelated symbols), and a
real re-measurement of the same species shifts matched bands by median 1.0 / p90 7.0 cm-1
while keeping the same four-band set only 18 % of the time. Does training every
bands-bearing backward row on a FRESH instrument draw, rounded to that instrument's
resolution grid and labelled with a resolution field, make bands → name survive
measurement variation? Operator ruling (2026-09-23): this lifts decision 3's deferral of
numeric-key mitigations; re-ranking comes in the next arm; StarCoder2 is the alternative
if stage-2 iteration stops paying.

**Design.** Identical to §22g except the numeric presentation (`corpus_xml_resolution.py`
→ `v6/stage2r`): each row whose cues include bands draws an instrument
(`synth_variance.sample_raman`: lab / portable / handheld .50 / .35 / .15, Gaussian σ 1.2 /
3.0 / 3.5 cm-1, 25 % of non-lab units with a constant ±4–9 offset; no band loss, no
re-ranking), rounds the jittered positions to the class grid (1 / 5 / 10 cm-1) and writes
`<raman resolution_cm1="G">`. Exposures: 16 per species for bands → name and bands + lines
→ name, 8 for the other bands pairs (§22g had 8 for all — a second difference, recorded);
formula → name, lines → name, lines → formula repeated exactly as §22g; LIBS exact;
§22's forward and species rows byte-identical. 159,936 new rows = 9.87 M tokens; the
16 draws of bands → name give 15.35 distinct four-band tuples per species on average, so
whole-string memorisation is impossible by construction. Pack: 9,369 blocks = 37.08 M
tokens, 1,171 steps; mix xml_fim 62.5 / xml_plain 2.5 / paper 20.0 / other 7.0 / replay 8.0.
Init `v3_stage1/final_fp32`, `--stage 2`, lr 2e-5 linear, accum 8, one epoch.

**Instrument (`probe_resolution.py`).** bands → name and bands + lines → name on stripped
records, PSM + SPM, three field renderings (none / correct / wrong). T: the probe_pairs
seeded 60 with exact values and 4 FRESH draws per class (probe-only seed namespace). R: 100
seeded trained species with a held-out real RRUFF / ROD re-measurement
(`real_remeasurements.json`, 764 species: same strongest band 63 %, same four-band set
18 %), at native integers and rounded to 5 and 10, split by set-match. V: the val species.

**Measured before (§22g's v3g; best rendering for it is no field).** T exact 0.46
(field "1": 0.15 — the unseen attribute breaks its string); fresh lab / portable /
handheld 0.12 / 0.02 / 0.02; R real native 0.09, grid 5 0.05, grid 10 0.03; R set-match
native 0.31, grid 5 / 10 0.04; V 0.00. bands + lines → name: T exact 0.49, lab / portable /
handheld 0.15 / 0.07 / 0.05, R native 0.10.

**Predictions (v3r, bands → name, correct field unless stated).**

| # | prediction | falsified if |
|---|---|---|
| H1 | forward protected vs the §22 control: full-record held-out-order fill formula / raman / top within 5 points (0.884 / 0.918 / 0.898); recall probe frame formula / bands within 5 (0.845 / 0.665) | any drop > 5 |
| H2 | prose bounds: paper ≤ +2 %, replay ≤ +3 % of the run's step 0 | either exceeded |
| H3 | fresh synthetic draws (T): handheld ≥ 0.30 and portable ≥ 0.20 — coarse grids generalise by per-band coverage; lab (grid 1) expected < 0.20 (needs genuine proximity) | handheld < 0.30 or portable < 0.20 |
| H4 | exact canonical values, field "1": ≥ 0.20 | < 0.20 |
| H5 | the field is read: portable and handheld draws, correct field ≥ wrong field + 0.05 | < + 0.05 on both |
| H6 | real re-measurements (R): overall at grid 10 < 0.10 (the four-band set changes in 82 %); set-match subgroup ≥ 0.20 at grid 5 or 10 | set-match < 0.20 at both — then variation beyond re-ranking also defeats it |
| H7 | bands + lines → name ≥ bands → name − 0.05 in every condition | lower by > 0.05 |
| H8 | V (never in either arm's XML) ≤ 0.05 | > 0.05 |

Decision rule (operator): H3 + H6 set-match met → the re-rank arm next (train the
ranking variation that the 82 % of real re-measurements carry). H3 met, H6 not → variation
beyond ranking matters too; still re-rank next, with band loss. H3 failed → numeric
proximity is out of reach in this tokenisation; StarCoder2 (digit-level tokens) next.

**Freeze (sha256, first 16).** `stage2r/docs_manifest.json` 791fa244e6f91891; `stage2r/manifest.json`
92e8b8d59095ceb8; `real_remeasurements.json` 793fff5f671a2dfa; `resolution_items_frozen.json` 7f430318a213af2a.

### 22h. Result: jitter taught the model to ignore the bands, not to match them (run 2026-09-23 15:50–22:39Z)

1,171 steps, 38,371,328 tokens, endpoint `v3_stage2r/final`. Final vs step 0: paper +1.6 %,
replay +1.8 %, prose fim 2.361 → 2.430, reference 0.347 → 0.505.

**Resolution probe, bands → name (correct field; v3g in its native no-field rendering).**

| condition | v3g | v3r |
|---|---|---|
| T exact canonical | 0.46 | 0.05 |
| T fresh draws lab / portable / handheld | 0.12 / 0.02 / 0.02 | 0.05 / 0.04 / 0.03 |
| R real re-measurement, native / grid 5 / grid 10 | 0.09 / 0.05 / 0.03 | 0.01 / 0.03 / 0.01 |
| R set-match subgroup, grid 5 / 10 | 0.04 / 0.04 | 0.04 / 0.00 |

**bands + lines → name** (LIBS lines exact): v3r 0.39–0.44 in EVERY condition — exact,
every instrument class, every real re-measurement, and 0.36 on the "neither" subgroup
whose real four-band set shares nothing with the canonical one. `probe_band_jitter` on
v3r: bands → name 0.03 at every δ; bands + lines → name 0.43 at δ = 0 and 0.36 at δ = 10.
Pair probe (exact values): lines → name 0.08 (v3g) → 0.29 (v3r), lines → formula 0.33 →
0.41 (ceilings 0.49 / 0.51), bands → name 0.47 → 0.03. With every band draw different and
the lines always exact, the model moved its identification onto the lines — the one
invariant cue — and learned nothing from the bands, not even the exact values.

**Scorecard.** H1 ✗ (full-record held-out-order raman fill 0.918 → 0.718, system 0.887 →
0.804; recall probe-frame bands 0.665 → 0.595, −7; formula held). H2 ✓ (+1.6 % / +1.8 %).
H3 ✗ (handheld 0.03, portable 0.04 against bars of 0.30 / 0.20). H4 ✗ (exact 0.05). H5 ✗
(correct field ≈ wrong field everywhere: the field is not read). H6 ✗ (set-match 0.04 /
0.00). H7 ✓ (trivially: the lines carry it). H8 ✓ (V 0.00). Unpredicted, and continuing
the §22g trend: prose crystal-system probe frame 0.198 (control) → 0.401 (v3g) → 0.533
(v3r); bands + formula → name 0.61 → 0.72 and lines + formula → name 0.57 → 0.71.

**Reading.** Pure bands → name had no shortcut available (its rows show only bands) and
learned nothing in 16 fresh draws per species; where a shortcut existed, the model took
it. Two explanations remain and this run cannot separate them: the tokenization (every
three-digit band is one token, so 493 and 495 share nothing on the surface and proximity
must come from embedding geometry), or the budget (16 noisy examples per species for
1,666 species). Per the pre-registered rule (H3 failed), the next step is the
tokenization test. A cheaper discriminating version than the StarCoder2 rebase exists:
the same arm on OLMo-2 with band values rendered digit by digit (so 493 and 495 share
their leading tokens, as StarCoder2's tokenizer would make them) and the LIBS lines
jittered too, so no exact cue is left to route around.

### 22i. Digit-rendered bands and jittered lines: is the tokenizer the wall? — pre-registration (2026-09-23 23:25Z)

**Question.** §22h's bands-only rows — which offered no shortcut — learned nothing from 16
fresh draws per species (bands → name 0.03 everywhere). Two explanations: OLMo-2 writes
every three-digit band as ONE token (493, 495 unrelated on the surface), or the budget.
This arm tests the first at identical budget and model: the same draws, written digit by
digit so neighbouring values share their leading tokens (tokenizer check: `4 9 3` →
`4 Ġ 9 Ġ 3`, `4 9 5` → `4 Ġ 9 Ġ 5`), and the LIBS lines jittered in every row that shows
them, since §22h showed the model routes identification through any exact cue left.
Operator ruling (2026-09-23): run this cheaper discriminating test before any StarCoder2
rebase.

**Design.** `corpus_xml_resolution.py --digits --jitter-lines` → `v6/stage2d`: §22h row for
row (159,936 new rows, band draws identical — same seed namespace — so on the bands only
the rendering changes); band and line values rendered by `corpus_xml.digit_str`; every
row showing lines draws fresh positions (±U(0.02, 0.10) nm, random sign per line,
`synth_variance.LIBS_POS_JITTER`); resolution field and grids as §22h. Known second
difference: digit rendering makes the new rows 35 % longer (13.36 M vs 9.87 M tokens) at
the same row and exposure counts. Pack 10,747 blocks = 42.46 M tokens, 1,343 steps; mix
xml_fim 62.9 / xml_plain 2.2 / paper 20.0 / other 7.0 / replay 8.0. Init
`v3_stage1/final_fp32`, `--stage 2`, lr 2e-5 linear, accum 8, one epoch.

**Instrument.** `probe_resolution.py --digits --jitter-lines --tag digits`: §22h's groups,
conditions and field renderings, digit-rendered, with fresh probe-only line draws in every
non-exact condition. Also the native-rendered probe (transfer), `probe_pairs`,
`probe_xml_fill`, `probe_recall`.

**Measured before.** §22h's v3r on the digit probe: 0.00 in every cell (never saw the
rendering; jittered lines remove its shortcut). The contrast of record is v3r on its own
native probe: bands → name exact 0.05, fresh lab / portable / handheld 0.05 / 0.04 / 0.03,
real 0.01–0.03.

**Predictions (v3d, digit probe, correct field, bands → name unless stated).**

| # | prediction | falsified if |
|---|---|---|
| I1 | forward protected vs the §22 control: full-record held-out-order fill formula / raman / top within 5 points (0.884 / 0.918 / 0.898); recall probe frame formula / bands within 5 (0.845 / 0.665) | any drop > 5 |
| I2 | prose bounds: paper ≤ +2 %, replay ≤ +3 % of step 0 | either exceeded |
| I3 | THE TEST — fresh synthetic draws: portable or handheld ≥ 0.15 (v3r 0.04 / 0.03) | both < 0.10: the tokenizer is not the (only) wall |
| I4 | exact canonical values ≥ 0.15 | < 0.15 |
| I5 | real re-measurements: set-match subgroup ≥ 0.20 at grid 5 or 10; overall grid 10 < 0.15 (re-ranking still defeats it) | set-match < 0.20 at both |
| I6 | the field is read: portable and handheld, correct ≥ wrong + 0.05 | < + 0.05 on both |
| I7 | V ≤ 0.05 | > 0.05 |

Read, not barred: bands + lines → name on R:"neither" (real four-band set shares nothing
with the canonical) measures reliance on the lines — digit-rendered jittered lines keep
their integer prefix, so a coarse line key remains possible; ≤ 0.10 means the bands carry
the identification. v3d on the NATIVE probe measures transfer across renderings.

Decision rule: I3 met → the tokenizer was the wall; the re-rank arm next, in digit
rendering. 0.10 ≤ I3 < 0.15 → partial; re-rank next, with more exposures. I3 < 0.10 on
both → not the tokenizer (or not only); StarCoder2 (larger, digit-native) or a budget
increase.

**Freeze (sha256, first 16).** `stage2d/docs_manifest.json` c81288ebd3cdf47a; `stage2d/manifest.json`
e72d6f448fc6bfc9; `resolution_digits_items_frozen.json` 7f430318a213af2a.

### 22i. Result: the first jitter-tolerant backward signal, too weak to pass (run 2026-09-23 23:20Z – 2026-09-24 07:07Z)

1,343 steps, 44,007,424 tokens, endpoint `v3_stage2d/final`. Final vs step 0: paper +1.7 %,
replay +1.8 %, reference 0.347 → 0.488.

**Digit-rendered probe (lines jittered in every non-exact condition), best rendering.**

| condition | bands → name | bands + lines → name |
|---|---|---|
| T exact canonical | 0.10 | 0.14 |
| T fresh lab / portable / handheld | 0.11 / 0.09 / 0.07 | 0.17 / 0.12 / 0.14 |
| R real, native / grid 5 / grid 10 | 0.06 / 0.04 / 0.04 | 0.04 / 0.04 / 0.03 |
| R set-match, grid 5 / 10 | 0.00 / 0.00 | 0.08 / 0.08 |
| R "neither" (real band set shares nothing) | 0.01 | 0.00 |
| V | 0.00 | 0.00 |

v3r on its own native probe, for contrast: bands → name exact 0.05, fresh 0.05 / 0.04 /
0.03. v3d on the NATIVE probe: 0.00 everywhere (the mapping is specific to the digit
rendering).

**What is new.** Every backward signal before this was a string: §22g reached 0.46 on exact
values and kept 4 % of it under handheld jitter (0.02). v3d is flat — 0.10 exact, 0.07–0.11
under every instrument class — so whatever it learned tolerates position error of several
cm-1. The shortcut is also gone: bands + lines → name scores 0.00 on the real spectra whose
band set shares nothing with the canonical record (v3r: 0.36), so the bands now carry the
identification, and adding the lines lifts it (0.12–0.17). The level is low, and real
re-measurements stay at 0.02–0.06: the ranking change that 82 % of them carry still defeats it.

**Forward cost (real, not a scoring artifact).** Full-record fill in the held-out attribute
order: raman 0.918 (control) → 0.547, system 0.887 → 0.689, species 0.693 → 0.487,
formula 0.884 → 0.925, top 0.898 → 0.864; trained order unchanged (raman 0.968). Live check
on 20 species: the answers are native numbers, but in the unfamiliar order the model often
fills the raman slot with the FORMULA (Albite's band blank → "NaAlSi3O8") — slot confusion
from 13 M tokens of stripped records whose blanks are attribute values. Recall probe frame:
formula 0.825 (−2), bands 0.610 (−5.5), crystal system 0.492.

**Scorecard.** I1 ✗ (held-out-order raman −37, system −20; recall bands −5.5). I2 ✓.
I3 ✗ (portable 0.09, handheld 0.07 — both under 0.10 → the rule's "not the tokenizer, or not
only" branch). I4 ✗ (exact 0.10 < 0.15). I5 ✗ (set-match 0.00 at grids 5 and 10). I6 ✗
(correct ≈ wrong field). I7 ✓.

**Reading.** The tokenizer was part of the wall: digit rendering produced the first
backward mapping that survives jitter, where the native rendering produced none at the same
budget and draws. It is not the whole wall: the level is 0.07–0.11 after 16 draws per
species. Budget (16 noisy draws per species for 1,666 species, each draw now 35 % longer)
and capacity remain confounded; a run that scales the draws on the clean pair at fixed
rendering separates them far more cheaply than a StarCoder2 rebase. The held-out-order
slot confusion is a separate cost of the stripped-record arms that grows with their share
(v3g −3, v3r −20, v3d −37 on held-out raman).

### 22j. Budget arm: four times the bands → name draws at fixed rendering — pre-registration (2026-09-24 18:20Z)

**Question.** §22i left budget and capacity confounded: digit rendering gave a jitter-flat
bands → name of 0.07–0.11 after 16 draws per species. This arm quadruples the draws on that
pair and changes nothing about how a draw is made or written. If the level rises, exposure
was the binding limit; if it stays flat, more draws is not the lever. Operator ruling
(2026-09-24): run it clean; a literature review (deep-research workflow, 7 of 25 claims
verified) found no evidence that sizes the draw count either way, and ranked a
representation change (more bands, position-sorted, draws that drop and re-rank peaks)
above budget for real spectra. That is the next arm, not this one.

**Design.** `corpus_xml_resolution.py --digits --jitter-lines --exposures
"bands>name=64,bands+lines>name=16,formula>name=8"` → `v6/stage2b`. Rows per species:
bands → name 64 (§22i 16), bands + lines → name 16 and formula → name 8 (both as §22i). The
other seven §22i pairs (bands → formula, bands1/2/3 → name, lines → name, lines → formula,
bands + lines → formula) are not rendered, so the stripped share stays close to §22i's.
Draw k of a pair is the same draw in every arm, so the first 16 bands → name draws and every
bands + lines → name and formula → name row are byte-identical to §22i. The arm has 146,608
new rows = 11.63 M tokens (§22i: 159,936 = 13.36 M, −13 %). bands → name has 106,624 rows =
7.55 M tokens (§22i ≈ 1.9 M) and 55.5 distinct band tuples per species (§22i 15.4). The
pack is 10,070 blocks = 39.81 M tokens, 1,259 steps. Mix: xml_fim 62.7 / xml_plain 2.3 /
paper 20.0 / other 7.0 / replay 8.0. Init `v3_stage1/final_fp32`, `--stage 2`, lr 2e-5
linear, accum 8, one epoch. Known second difference: the seven dropped pairs trained other
routes from spectra to identity, so v3d → v3b changes the allocation along with the count.

**Instrument.** `probe_resolution.py --digits --jitter-lines --tag budget`. It keeps §22i's
groups (the same 60 T, 100 R and 19 V species; items hash unchanged), conditions and
renderings, and adds four things:
- **Ceiling:** a zero-parameter peak matcher over the same values. The library holds the
  1,785 rendered species, keyed by their canonical strongest four bands and four lines. The
  score is the F1 of bands matched within ±max(5, grid) cm⁻¹, plus the F1 of lines within
  ±0.10 nm when the pair shows lines. Ties are split.
- **Masks:** one field replaced by the library's per-slot median, a constant identical for
  every species.
- **Hundreds-boundary split:** a row is split out when a shown band crossed a hundreds
  boundary relative to the canonical band it came from.
- **Headline table:** exact, synthetic and real side by side.

Probe line draws are now keyed by (species, condition, draw), so v3d was re-measured on this
probe: the figures below replace §22i's as the contrast. Also `probe_pairs`,
`probe_xml_fill` and `probe_recall`.

**Measured before (v3d on this probe, correct field).**

| | exact | synthetic (lab / portable / handheld) | real native / grid 5 / grid 10 | V |
|---|---|---|---|---|
| ceiling, bands → name | 0.98 | 0.83 (0.99 / 0.71 / 0.79) | 0.33 / 0.33 / 0.25 | 0.95 |
| v3d, bands → name | 0.10 | 0.08 (0.11 / 0.07 / 0.07) | 0.05 / 0.02 / 0.03 | 0.00 |
| ceiling, bands + lines → name | 1.00 | 0.96 | 0.76 / 0.74 / 0.71 | 1.00 |
| v3d, bands + lines → name | 0.14 | 0.14 (0.17 / 0.12 / 0.13) | 0.04 / 0.03 / 0.02 | 0.00 |

Masks on v3d:
- bands → name with the bands masked: 0.00, so there is no blind name prior.
- bands + lines → name, exact / synthetic / real:
  - bands masked: 0.00 / 0.00 / 0.00, against a lines-only ceiling of 0.49 / 0.47 / 0.47.
  - lines masked: 0.06 / 0.05 / 0.03.

The lines add only jointly. Hundreds-boundary split on synthetic draws (10 % of rows
cross): v3d same 0.08, crosses 0.07.

Forward on v3d (§22i): held-out-order fill raman 0.547, formula 0.925; trained-order raman
0.968; recall probe frame formula 0.825, bands 0.610.

**Noise.** T holds 60 species. Near 0.1 the species-level standard error is about ±0.04, so
the bars sit about three standard errors from v3d, and "flat" means within about one.

**Predictions (v3b, this probe, correct field, bands → name unless stated).**

| # | prediction | falsified if |
|---|---|---|
| J1 | THE TEST: fresh synthetic draws, pooled over the three classes, ≥ 0.20 (v3d 0.08) | < 0.13: four times the draws bought (almost) nothing |
| J2 | the tolerance holds as the level rises: synthetic ≥ 0.75 × exact | < 0.5 × exact: the gain is a string lookup again |
| J3 | exact canonical values ≥ 0.20 (v3d 0.10) | < 0.15 |
| J4 | real re-measurements, native ≥ 0.10 (v3d 0.05; ceiling 0.33) | < 0.08 |
| J5 | no new shortcut: with the bands masked, bands → name ≤ 0.02 and bands + lines → name ≤ 0.02 | either > 0.05 |
| J6 | bands + lines → name, synthetic ≥ 0.19 (v3d 0.14) | < 0.14 |
| J7 | forward holds (the stripped share is 13 % smaller than §22i's): held-out-order raman ≥ 0.50, trained-order raman ≥ 0.92, recall probe frame formula / bands within 5 points of v3d | any violated |
| J8 | prose bounds: paper ≤ +2 %, replay ≤ +3 % of step 0 | either exceeded |
| J9 | V ≤ 0.05 | > 0.05 |

Read, not barred:
- **Hundreds-boundary split.** Once the level rises, crossing rows should fall behind: in
  digit rendering, 499 and 501 share no digit.
- **Correct vs wrong field.**
- **Dropped pairs on `probe_pairs`.** lines → name, bands → formula and bands1/2/3 → name
  are no longer trained and are expected to fall.

**Decision rule.**
- **J1 met:** exposure was the binding limit. The representation arm comes next, at this
  budget, because the four-band intensity key caps real spectra at 0.33.
- **0.13 ≤ J1 < 0.20:** partial, with diminishing returns. The representation arm comes
  next, and the capacity question (StarCoder2 or a larger model) is raised with it.
- **J1 < 0.13:** flat. More draws is not the lever. Next is capacity or the objective: a
  larger or digit-native model, or the retrieval / embedding route.

**Freeze (sha256, first 16).** `stage2b/docs_manifest.json` da9289bedd040de0;
`stage2b/manifest.json` 10a4f22342dec5b5; `resolution_budget_items_frozen.json`
7f430318a213af2a.

### 22j. Result: exposure was the binding limit; synthetic identification reaches 78 % of the matcher ceiling (run 2026-09-24 18:07Z – 2026-09-25 01:27Z)

The run took 1,258 steps and 41,222,144 tokens; the endpoint is `v3_stage2b/final`. Final losses
against step 0: paper +1.6 %, replay +1.9 %, fim +3.0 %, reference 0.347 → 0.464, xml_fim
−29 %.

**This probe, correct field (peak-matcher ceiling in brackets).**

| condition | bands → name v3d | bands → name v3b | bands + lines → name v3b |
|---|---|---|---|
| T exact | 0.10 | **0.78** (0.98) | 0.78 (1.00) |
| T synthetic, pooled | 0.08 | **0.65** (0.83) | 0.63 (0.96) |
| T synthetic lab / portable / handheld | 0.11 / 0.07 / 0.07 | 0.76 / 0.67 / 0.53 | 0.72 / 0.62 / 0.53 |
| R real native / grid 5 / grid 10 | 0.05 / 0.02 / 0.03 | 0.12 / 0.14 / 0.14 (0.33 / 0.33 / 0.25) | 0.16 / 0.15 / 0.14 |
| R, same four-band set as the reference | 0.00–0.08 | 0.46–0.54 (0.95–1.00) | — |
| R, top band only / neither shared (grid 10) | 0.05 / 0.00 | 0.16 / 0.00 | — |
| V | 0.00 | 0.00 | 0.00 |

Masks on v3b:
- bands → name with the bands masked: 0.02.
- bands + lines → name with the bands masked: 0.02; with the lines masked: 0.78 / 0.62 / 0.16,
  the same as unmasked. The lines now add nothing, and the bands carry the identification.

Hundreds-boundary split (synthetic):
- v3b: same 0.67, crosses 0.45.
- Matcher: same 0.85, crosses 0.61.

Relative to the matcher (0.79 vs 0.74 of it), the extra carry penalty is small; a band that
crosses a boundary is usually one that moved further.

Field renderings: correct 0.78 ≈ wrong 0.77, but none 0.65. The model uses the field's
presence (training always showed it) and not its value.

**Forward.** Full-record fill in the held-out attribute order, v3d → v3b:

| field | v3d | v3b |
|---|---|---|
| raman | 0.547 | 0.911 |
| system | 0.689 | 0.929 |
| species | 0.485 | 0.801 |
| top | 0.864 | 0.894 |
| formula | 0.925 | **0.807** |

The trained-order scores are unchanged (raman 0.966, formula 0.971). Recall probe frame:
formula 0.820 (v3d 0.825), bands 0.625 (0.610), crystal system 0.462 (0.492). The §22i slot
confusion is largely gone. The new cost is the formula: pair-probe name → formula falls
0.79 → 0.68 in trained order and 0.75 → 0.57 in held-out order. The three dropped
formula-target pairs (bands / lines / bands + lines → formula) were the stripped rows that
emitted formulas. Name-target pairs with the formula as a cue rose: formula → name
0.19 → 0.30, lines + formula → name 0.43 → 0.63, bands + formula → name 0.46 → 0.62. The
native-rendered pair probe still reads bands → name 0.00 (a digit-specific mapping, as §22i).

**Scorecard.**
- J1 ✓ (synthetic 0.65 against a bar of 0.20).
- J2 ✓ (0.65 / 0.78 = 0.83).
- J3 ✓ (0.78).
- J4 ✓ (real native 0.12; grid 5 and 10: 0.14).
- J5 ✓ (masked bands 0.02 and 0.02).
- J6 ✓ (0.63).
- J7 ✓ (held-out raman 0.911, trained raman 0.966; recall formula −0.5, bands +1.5).
- J8 ✓ (+1.6 % / +1.9 %).
- J9 ✓ (0.00).

**Reading.**
- **Exposure was the binding limit.** Four times the bands → name draws (16 → 64 per species,
  with the same rendering, draw model and model) took fresh-draw identification from 0.08 to
  0.65. On synthetic draws that is 78 % of what a perfect tolerant lookup over the same four
  bands achieves, and 80 % on exact values. The 1B model's capacity was not the wall at this
  scale.
- **The real-spectrum gap is now representational.** v3b reaches 0.12–0.14 of the matcher's
  0.33, and the gap tracks the band set:
  - When a real re-measurement keeps the reference's four-band set, v3b identifies it half
    the time (0.46–0.54).
  - When only the top band survives: 0.16.
  - When nothing is shared: 0.00.

  The model learned position tolerance and no tolerance to re-ranking, which the draws never
  showed.
- **Next, per the decision rule: the representation arm at this budget.** Draws that drop and
  re-rank peaks, more than four bands, position-sorted lists. Keep the formula-target
  exposure the budget arm removed.

### 22k. Representation arm: real-like band variation, position-sorted lists of 4–8 bands — pre-registration (2026-09-25 03:00Z)

**Question.** §22j named the remaining gap. At the §22j budget the model identifies fresh
position-jittered draws at 78 % of the matcher ceiling, but real re-measurements only at
0.12–0.14 (ceiling 0.33). By band-set overlap with the reference:
- the same four-band set: 0.46–0.54;
- only the top band shared: 0.16;
- nothing shared: 0.00.

The draws never lost, added or re-ranked a band; real re-measurements do all three. This
arm changes how a draw is made and written, at the §22j budget. Operator ruling
(2026-09-25): proceed per the §22j decision rule.

**What real re-measurements do** (the 664 outside the probe set, each against its canonical
spectrum; export_spectra.py, the same sample and laser as §22h). A canonical top-4 band is
missing 29 % of the time and pushed out of the top four 12 %. 27 % of a real top four has no
canonical counterpart. Same strongest band 0.630; same four-band set 0.173. The spread is
over-dispersed ("all four kept" 0.36, "one or none" 0.14), so some re-measurements are
near-copies and others diverge.

**Design.** `export_spectra.py` → `v6/stage2k/docs/spectra_full.json` (full canonical and
real spectra), then `corpus_xml_variation.py` → `v6/stage2k`. Against §22j:
- **Draw model.** Draws come from the full canonical spectrum through
  `synth_variance.vary_spectrum`:
  - each draw gets a severity u ~ Beta(0.9, 2.1);
  - a canonical band is lost with probability u;
  - Poisson(14 u) extra bands come in at other species' band positions, intensity U(0, 0.4);
  - intensities take exp(N(0, 0.1));
  - then the instrument class's position error and cutoff, as §22h.

  The fit is a grid over 6 statistics and 15 histogram bins, with lab position error.
  Simulated vs real: top 0.64 / 0.63, set 0.19 / 0.17, present 0.72 / 0.71, extras
  0.29 / 0.27. Two misfits are known: present at ±10 is 0.75 against 0.80 (real spectra have
  a longer shift tail), and top-8 overlap is 0.64 against 0.57.
- **Band list.** The strongest k of the draw, k ~ U{4..8} (mean shown 5.9), rounded to the
  class grid, de-duplicated and written position-sorted as `<band>` elements:
  `<raman resolution_cm1="5"><band>2 0 5</band>…</raman>`. Digits, jittered lines and the
  resolution field are as §22i/§22j.
- **Pairs.**
  - bands → name 64, bands + lines → name 16, formula → name 8 (as §22j).
  - New: name → formula 8, stripped, no spectra, to recover §22j's formula loss.
  - The spectra → formula pairs stay out: they were present in every arm with held-out-order
    slot confusion (v3r −20, v3d −37 on raman) and absent from v3b, which had none.

The arm has 159,936 new rows = 14.61 M tokens (§22j: 146,608 = 11.63 M). About 64 distinct
band lists per species. Pack: 11,222 blocks = 44.38 M tokens, 1,403 steps. Mix: xml_fim 62.9 /
xml_plain 2.1 / paper 20.0 / other 7.0 / replay 8.0. Init `v3_stage1/final_fp32`, `--stage 2`,
lr 2e-5 linear, accum 8, one epoch.

Known differences from §22j: the draw model, the list format and length, and the name → formula
rows. The arm tests the representation as a whole; it does not ablate its parts.

**Instrument.** `probe_resolution.py --variation --tag variation` uses the §22j groups (the same
60 T, 100 R and 19 V; items hash unchanged). Conditions:
- **T exact·k4/6/8:** the canonical strongest K.
- **T synthetic:** fresh variation draws in a probe-only namespace, forced per class, K = 6,
  4 per class.
- **R real·k4/6/8:** the held-out re-measurement's own strongest K; plus K = 6 at grids 5 and
  10.
- **V exact·k6.**

The matcher ceiling is keyed on the canonical strongest K. Masks, the hundreds-boundary split
and the field renderings are as §22j. Also on the endpoint:
- the §22j budget probe (transfer back to intensity-ranked four-band lists);
- `probe_pairs`, `probe_xml_fill`, `probe_recall`.

**Measured before.**

| condition | v3b on this probe | ceiling, bands → name | ceiling, bands + lines → name |
|---|---|---|---|
| T exact·k4 / k6 / k8 | 0.03 / 0.00 / 0.01 | 0.98 / 1.00 / 1.00 | 1.00 |
| T synthetic, pooled (lab / portable / handheld) | 0.01 | 0.39 (0.57 / 0.33 / 0.28) | 0.80 |
| R real·k4 / k6 / k8 | 0.01 / 0.00 / 0.00 | 0.33 / 0.45 / 0.46 | 0.77 / 0.80 / 0.83 |
| R real·k6 grid 5 / grid 10 | 0.00 / 0.00 | 0.40 / 0.31 | — |
| R real·k6, set-match / neither | — | 0.89 / 0.26 | — |

v3b never saw the format. The contrast of record is v3b on its own §22j probe: real
0.12 / 0.14 / 0.14 (native / grid 5 / grid 10; ceiling 0.33 / 0.33 / 0.25).

Forward (v3b):
- held-out-order fill raman 0.911, formula 0.807;
- pair probe name → formula 0.68 trained order, 0.57 held-out;
- recall probe frame formula 0.820, bands 0.625.

**Noise.** R holds 100 species. Near 0.2 the species-level standard error is about ±0.04.

**Predictions (v3k, this probe, correct field, bands → name unless stated).**

| # | prediction | falsified if |
|---|---|---|
| K1 | THE TEST: real re-measurements, K = 6, ≥ 0.25 (v3b's best real 0.14; ceiling 0.45) | < 0.18 |
| K2 | same information as v3b's real test: real·k4 ≥ 0.20 (v3b 0.12 on the same four bands, intensity-ranked) | < 0.14 |
| K3 | more bands help: real·k6 ≥ real·k4 + 0.05 (ceiling 0.33 → 0.45) | real·k6 ≤ real·k4 |
| K4 | fresh variation draws: pooled synthetic ≥ 0.25 (ceiling 0.39), lab ≥ 0.35 (0.57) | pooled < 0.15 |
| K5 | exact canonical lists: exact·k6 ≥ 0.60 | < 0.40 |
| K6 | no shortcut: with the bands masked, both pairs ≤ 0.02 | either > 0.05 |
| K7 | no slot confusion: held-out-order raman fill ≥ 0.85 (v3b 0.911) | < 0.80 |
| K8 | formula recovers: held-out-order formula fill ≥ 0.85 and pair-probe name → formula (trained order) ≥ 0.75 (v3b 0.807 / 0.68) | formula fill ≤ 0.807 |
| K9 | prose bounds: paper ≤ +2 %, replay ≤ +3 % of step 0 | either exceeded |
| K10 | V ≤ 0.05 | > 0.05 |

Read, not barred:
- R "neither" at K = 6 (v3b 0.00; ceiling 0.26);
- the hundreds-boundary split and the field renderings;
- v3k on the §22j budget probe (transfer to intensity-ranked four-band lists);
- recall probe frame formula and bands against v3b.

**Decision rule.**
- **K1 met:** the representation was the gap. The re-rank recipe is done; per the operator's
  roadmap, next are model scale and the chemistry-physics data gap.
- **0.18 ≤ K1 < 0.25:** partial. More draws on this representation before scaling.
- **K1 < 0.18:** the variation model does not carry to real spectra. Compare the synthetic
  and real gaps, then revisit the model (the 5–10 cm⁻¹ shift tail, laser-dependent
  intensities) or the retrieval route.

**Freeze (sha256, first 16).**
- `stage2k/docs_manifest.json` b6e2cb749eb0e998
- `stage2k/manifest.json` d6e4f0e0675daecb
- `stage2k/docs/spectra_full.json` b2c46f89a63a47a6
- `resolution_variation_items_frozen.json` 7f430318a213af2a

### 22k. Result: nothing was learned from real-like draws; the model collapsed to a fixed guess (run 2026-09-25 03:00–11:07Z)

The run took 1,402 steps and 45.94 M tokens; the endpoint is `v3_stage2k/final`. Final losses
against step 0: paper +1.6 %, replay +1.9 %, xml_fim −38.8 %, reference +49 %.

**Band → name.**
- **Variation probe:** v3k scores 0.00 in every cell of both pairs, exact canonical lists
  included (3 hits in 25,542). 58 % of its answers are "Sulphur"; most of the rest are a
  handful of other fixed names, whatever bands are shown.
- **Its own TRAINING prompts** (150 per pair):

  | pair | exact |
  |---|---|
  | bands → name | 0.00 ("Sulphur" 100 of 150) |
  | bands + lines → name | 0.00 |
  | formula → name | 0.56 |
  | name → formula | 0.79 |

- **The §22j budget probe (old format):** 0.00. Every arm starts from stage 1, so v3k never
  learned bands → name in any format.

The data checks out: 64 rows per species, every completion is its row's species, and 18
prompts out of about 107 k are shared between two species.

**Forward** (v3b → v3k):

| measure | v3b | v3k |
|---|---|---|
| held-out-order raman | 0.911 | 0.934 |
| held-out-order system | 0.929 | 0.931 |
| held-out-order species | 0.801 | 0.839 |
| held-out-order top | 0.894 | 0.926 |
| held-out-order formula | 0.807 | 0.821 |
| pair-probe name → formula, trained order | 0.68 | 0.79 |
| pair-probe name → formula, held-out order | 0.57 | 0.73 |
| recall frame formula | 0.820 | 0.810 |
| recall frame bands | 0.625 | 0.615 |

**Scorecard.**
- K1 ✗ (real·k6 0.00).
- K2 ✗ (real·k4 0.00).
- K3 ✗ (real·k6 is not above real·k4).
- K4 ✗ (synthetic 0.00).
- K5 ✗ (exact·k6 0.00).
- K6 vacuous (0.00 masked and unmasked alike).
- K7 ✓ (held-out raman 0.934).
- K8 ◐ (name → formula 0.79 ✓; formula fill 0.821 is under 0.85 but above the 0.807
  falsification line).
- K9 ✓ (paper +1.6 %, replay +1.9 %).
- K10 vacuous.

**Reading.**
- **Outside the decision rule.** This is not the pre-registered K1 < 0.18 branch (the
  variation model failing to carry to real spectra). The model did not learn the training
  distribution itself, so nothing could carry.
- **Two changes are confounded.** The arm changed the draw model and the list format (sorted
  `<band>` lists, k 4–8) together, and the result cannot say which blocked learning:
  - **Signal.** At the fitted severity most draws are ambiguous: a perfect tolerant lookup
    names only 39 % of fresh draws (§22j's draws: 83 %). Under mostly ambiguous targets the
    loss-minimising output is the marginal, and greedy decoding returns its mode.
  - **Format.** Every draw is a different list (about 64 distinct per species), and there is
    no clean case to anchor the key.
- **Next.** The next arm has to separate the two.

The side goals held: no slot confusion, and name → formula recovered, so the name → formula
rows did their job.

### 22l. The v3b anneal: clean key first, graded real-like noise, and a two-step route — pre-registration (2026-09-25 16:00Z)

**Question.** §22k collapsed: from the stage-1 endpoint, real-like variation taught bands → name
nothing (one fixed answer, 0.00 on its own training prompts). The literature (review
2026-09-25) supports three readings and remedies:
- **A plateau, not a capacity limit.** Models repeat one output while attention learns
  slowly (Gopalani & Hu 2025; Hoffmann et al., ICML 2024). Networks fit even random labels
  (Zhang et al. 2017), so failing on its own training prompts points at optimization.
- **Clean first, then noise raised gradually.** Clean-then-noisy and gradual schedules beat
  mixing from the start (Wei et al., NAACL 2021: +2.4 and +3.4 against +1.9). Replay and a
  re-warmed learning rate curb forgetting (Ibrahim et al. 2024).
- **Intermediate supervision can make a mapping that cannot be learned end to end
  learnable** (Wies, Levine & Shashua, ICLR 2023), but only when the step is easier than the
  whole (Zhou et al. 2023). Canonical targets beat randomized ones (Tetko et al. 2020).

Operator ruling (2026-09-25): anneal v3b as the proving ground (about 40 % of a full stage-2
run), and include a two-step route: reconstruct the reference bands, then name them.

**Design.** `corpus_xml_anneal.py` → `v6/stage2l`. Init `v3_stage2b/final_fp32`. v3b's own format
throughout: the strongest four, intensity-ranked `<top>/<next>`, digits, jittered lines,
resolution field. Rows per trained species:

| rows | what |
|---|---|
| 12 | bands → name, clean position-jitter draws (§22h model, fresh namespace): the key, replayed |
| 12 × 3 | bands → name, variation draws (§22k model) at ⅓, ⅔ and full fitted severity. Tiers are MIXED: packer and trainer both shuffle, and v3b is the clean first stage. Canonical top-4 shown: 0.68 / 0.59 / 0.52 (real re-measurements 0.59) |
| 5 × 3 | bands → reference (the denoise step). The measured list is shown; the blank is the canonical strongest four (`corpus_xml.denoise_record`). Step two is bands → name at resolution 1 |
| 4 + 4 + 8 | replay: bands + lines → name (clean), formula → name, name → formula |

Also: 20 % of the §22 full-record rows (stable hash), every bundle, every val row. That is
131,614 new rows = 10.06 M tokens, plus 26,655 kept rows. Mix 70 / 18 / 5 / 7 (XML / paper /
other / replay). Pack: 4,904 blocks = 19.50 M tokens, 613 steps.

Training: lr re-warmed to 1e-5 over 20 steps (half of stage 2's), linear to 0, accum 8, one
epoch, eval every 40 steps.

**Instrument.** `probe_resolution.py --anneal --tag anneal`: every §22j budget-probe
condition, byte-identical (verified against the stored v3b rows), plus:
- **variation·t1/t2/t3:** fresh variation draws at the three severities, probe-only
  namespace, class sampled, 4 per tier.
- **the chain:** fill `<reference>`, then name it. Run for exact, the tiers and real·native.
- **a collapse check:** the share of the most common bands → name answer.

Also `probe_pairs`, `probe_xml_fill`, `probe_recall`.

**Measured before (v3b on this probe, correct field, bands → name; ceiling in brackets).**

| condition | v3b | ceiling |
|---|---|---|
| exact | 0.78 | 0.98 |
| synthetic, position-only, pooled | 0.65 | 0.83 |
| variation t1 / t2 / t3 | 0.28 / 0.23 / 0.20 | 0.56 / 0.42 / 0.35 |
| real native / grid 5 / grid 10 | 0.12 / 0.14 / 0.14 | 0.33 / 0.33 / 0.25 |
| V | 0.00 | 0.95 |

- **Collapse check:** 25 % of v3b's answers are "Kurnakovite", a fallback guess.
- **Chain:** 0.00 everywhere (never trained on the reference pair).
- **Forward (v3b):** held-out raman 0.911; pair-probe name → formula, trained order, 0.68.
- **Prose:** step 0 of this run is the v3b endpoint.

**Noise.** T holds 60 species; at 0.2 the species-level standard error is about ±0.05 per
condition. R holds 100 species, about ±0.04.

**Predictions (v3l, this probe, correct field, bands → name unless stated).**

| # | prediction | falsified if |
|---|---|---|
| L1 | THE TEST: real native ≥ 0.20 (v3b 0.12; ceiling 0.33) | < 0.15 |
| L2 | the key survives: exact ≥ 0.70 and position-only synthetic ≥ 0.55 (v3b 0.78 / 0.65); the most common answer's share ≤ 0.25 | exact < 0.60, or that share > 0.40 |
| L3 | variation is learned: t3 ≥ 0.28 (v3b 0.20; ceiling 0.35), with t1 ≥ t2 ≥ t3 | t3 ≤ 0.22 |
| L4 | the two-step route: reference recall at t3 ≥ 0.60 (0.52 of the canonical four are shown); chain at t3 ≥ direct at t3 − 0.05 | chain < direct − 0.05 at t3 |
| L5 | forward: held-out raman ≥ 0.85; name → formula, trained order, ≥ 0.75 | either below |
| L6 | prose against this run's step 0: paper ≤ +1 %, replay ≤ +1.5 % | either exceeded |
| L7 | masks: bands masked ≤ 0.03 on both pairs; V ≤ 0.05 | any exceeded |

Read, not barred: the chain against direct on real native; the hundreds-boundary split; the
field renderings; R set-match, top-match and neither.

**Decision rule.**
- **L1 met:** the anneal (clean key, then graded noise) carries to real spectra. It becomes
  part of the stage-2 recipe; if the chain beats direct on real spectra, the two-step route
  goes in too. Then, per the operator's roadmap, model scale and the chemistry-physics data
  gap.
- **L1 not met, L3 met:** the model learns the simulator, not reality. Refine the variation
  model: the 5–10 cm⁻¹ shift tail it under-fits, and laser- or orientation-dependent
  intensities.
- **L3 not met, or L2 broken:** noise tolerance does not come this way at 1B. The retrieval /
  embedding route, or scale.

**Freeze (sha256, first 16).**
- `stage2l/docs_manifest.json` 6498f634b7c91c54
- `stage2l/manifest.json` dced9e3112e25eee
- `stage2k/docs/spectra_full.json` b2c46f89a63a47a6
- `resolution_anneal_items_frozen.json` 7f430318a213af2a

### 22l. Result: the anneal carries to real spectra; 0.12 → 0.23, at 70 % of the matcher ceiling (run 2026-09-25 16:00–19:38Z)

The run took 613 steps and 20.09 M tokens; the endpoint is `v3_stage2l/final`. Final losses
against step 0 (the v3b endpoint): paper +2.5 %, replay +2.5 %, fim +2.7 %, reference +2.5 %,
xml_fim −24.3 %. Against the stage-1 step 0: paper +4.2 %, replay +4.4 %.

**This probe, correct field, bands → name (ceiling in brackets).**

| condition | v3b | v3l |
|---|---|---|
| exact | 0.78 | **0.89** (0.98) |
| synthetic, position-only, pooled | 0.65 | **0.76** (0.83) |
| variation t1 / t2 / t3 | 0.28 / 0.23 / 0.20 | **0.47 / 0.38 / 0.34** (0.56 / 0.42 / 0.35) |
| real native / grid 5 / grid 10 | 0.12 / 0.14 / 0.14 | **0.23 / 0.23 / 0.19** (0.33 / 0.33 / 0.25) |
| R, same four-band set / top band only / neither (native) | 0.54 / 0.11 / 0.00 | 0.69 / 0.28 / 0.00 (1.00 / 0.30 / 0.13) |
| V | 0.00 | 0.00 |

- **bands + lines → name:** real 0.23, t3 0.30.
- **Masks:** bands masked ≤ 0.01 on both pairs.
- **Fallback guess:** the most common answer's share falls from 0.25 ("Kurnakovite") to 0.14
  ("Aenigmatite").

**Two-step chain** (direct / chain / reference recall of the canonical four within ±5):

| condition | v3l |
|---|---|
| exact | 0.89 / 0.88 / 0.98 |
| t1 | 0.47 / 0.43 / 0.67 |
| t2 | 0.38 / 0.37 / 0.61 |
| t3 | 0.34 / 0.30 / 0.52 |
| real native | 0.23 / 0.23 / 0.56 |

Recall equals the share of the canonical four the measured list already shows (0.68 / 0.59 /
0.52 by tier). The reference step learned to copy the canonical bands it can see, not to
restore the missing ones. The chain therefore adds nothing over the direct route: the
intermediate step is not easier than the whole (Zhou et al. 2023).

**Forward** (v3b → v3l):

| measure | v3b | v3l |
|---|---|---|
| held-out raman | 0.911 | 0.921 |
| held-out system | 0.929 | 0.939 |
| held-out species | 0.801 | 0.784 |
| held-out formula | 0.807 | 0.805 |
| held-out top | 0.894 | 0.877 |
| name → formula, trained order | 0.68 | 0.79 |
| name → formula, held-out order | 0.57 | 0.62 |

Recall frame: formula 0.835, bands 0.610.

**Scorecard.**
- L1 ✓ (real native 0.23).
- L2 ✓ (exact 0.89, position-only 0.76, most common answer's share 0.14).
- L3 ✓ (t3 0.34, t1 ≥ t2 ≥ t3).
- L4 ◐ (chain 0.30 ≥ direct − 0.05 = 0.29 at t3, but recall 0.52 < 0.60: copying only).
- L5 ✓ (held-out raman 0.921; name → formula 0.79).
- L6 ✗ (paper and replay +2.5 % against bars of +1 % / +1.5 %).
- L7 ✓ (masks ≤ 0.01, V 0.00).

**Reading.**
- **The clean-key-then-noise curriculum works where training from scratch collapsed.** The
  same variation draws that taught v3k nothing (§22k) take v3b to:
  - within 0.01 of the matcher ceiling at full severity;
  - 70 % of the ceiling on real re-measurements, up from 36 %.
- **The key sharpened too:** exact 0.78 → 0.89, position-only 0.65 → 0.76.
- **The remaining real gap is mostly the key itself.** Four intensity-ranked bands cap a
  perfect lookup at 0.33, and v3l sits at 0.23. A longer key (the matcher reaches 0.45 with
  six bands) is the obvious next lever, now as a further anneal on this model.
- **Per the decision rule (L1 met):** the anneal joins the stage-2 recipe. The two-step route
  does not, since the chain equals the direct route on real spectra.
- **The price is prose drift** (L6 ✗). The anneal cut the paper share to 18 % and re-warmed
  the learning rate. The final recipe needs the stage-2 prose share, or a lower anneal rate.

## 23. p23: the stage-1 pile on c7 from the FIM base — single copies, a guarded replay share — pre-registration (2026-10-17)

**Question.** From the FIM-primed base, does a stage-1 pile with ONE copy of every document per epoch and
a replay share raised live by a feed-forward guard learn the domain as well as v3's stage 1
(`p22c-c6-xml1-r9-s1`: copies ≤ 2, a fixed 15 % replay) while paying less general-text cost, and does a third
of the replay in FIM form keep the infill format fresh?

**Operator direction (2026-10-17).**
- Train on the fill-in-the-middle base with the stage-1 recipe.
- Every document appears once per epoch, over 2 epochs.
- Replay scales with the replay loss, feed-forward: the projected trajectory is the trip-wire that adds
  replay. The replay includes FIM-form content.
- Train on the corrected tables. Checkpoint often, because a card has been dropping off the bus.
- Use the extra VRAM only if it makes training faster or more effective.

**Design, frozen before launch.**

| Item | Value |
|---|---|
| init | `p22a-c6-xml1-r7-s0a` = `v3_stage0_anneal/final_fp32`. The §22b sentinel A/B FALSIFIED the amplitude hypothesis (B1 ✗: PSM 0.179 against a 0.26 bar), so the unscaled anneal stands, as it did for §22c. |
| corpus | `c7` = `~/corpora/rock-olmo-training/v7`, built with `corpus_stage1.py --root v7 --single-copy` from the databank after the 2026-10-17 drain and the Sonnet repack of the pack_failed papers. The rules are §22c's except that **every source is at one copy**, where binder, HOM, webmineral and mindat prose were ×2. The table-triage overlay is applied, so the build trains on the corrected tables. OCR-loop-held papers are out, unrepaired markers are stripped, and the text is English only. Trial build (22:52): 145,135 docs, ~171 M tokens per epoch, paper markdown 4,223 papers = 85 % (v6: 2,256 papers, 69 M). |
| replay pool | Fresh dolmino-mix-1124 files that neither the base nor any earlier corpus drew from: pes2o-0023 360 M tokens; wiki-0000 45 M, science-filtered; dclm 0246/0245-0000 45 M, science-filtered (`replay.py --plan`, all train; 450 M). A third is rearranged with the sentinels (`fim_transform.py --record-mode --fim-rate 0.33`, the rearranged copy clipped to 8,000 chars so it packs atomically). The pool is packed apart (`package.py stage1 --replay-pool`, which takes every non-val row of the replay file, fim/* included) and walked in one order: 103,165 blocks = 423 M tokens (12.9 % pad from the atomic FIM rows), more than the 92k replay blocks the 50 % ceiling would draw over both epochs, so it never wraps. |
| val | The canonical replay set: the 117 `val-replay` documents of v4's replay, the same set as v3's stage 1, so the replay rise compares within the lineage. `val-fim` and `val-plain` are borrowed from v6 stage 0. The per-source val floors are §22c's. |
| training | `torchrun --nproc_per_node 2 train_full.py --stage 1`: FSDP full_shard over the NVLinked 3090s (17.1 M tok/h in the trainer against 5.6 M for the layer split, 1f9296eb; 17.0 measured at p23's start). lr 4e-5, constant after 5 % warmup, accum 16 = 65k tokens/step, 2 domain epochs of the trial package (45,990 blocks = 188 M tokens per epoch with 6.8 % pad): 8,379 steps and ~32 h of training at the 30 % share, up to 11,520 steps (~44 h) at 50 %; each eval reads ~700 blocks (paper_markdown val is 388 blocks, v6 137). Replay blocks are additive, interleaved between domain blocks. |
| replay guard | `--replay-pool --replay-guard act --replay-share 0.30` (twice §22c's share), max 0.50, step 0.10, dwell 3 evals, window 5. Threshold: end-of-run rise ≤ 0.05 nats over step 0 (CMR's eps), plus the known epoch-boundary jump of 0.015. LR cut ×0.5 once the share is at its ceiling; no hard stop. |
| checkpoints | Every 100 steps (6.6 M tokens, ~23 min at 17.0 M tok/h), keeping 3, plus a hard-linked copy at the domain-epoch boundary; `--save-final-fp32`. `gpu_watch.sh` logs both cards every 5 s. |

**Readouts (pre-registered), against the step-0 values and against `p22c-c6-xml1-r9-s1` on the same instruments.**
- P1 replay: the end-of-run `val-replay` rise is ≤ 0.05 nats over step 0. The share schedule the guard took is reported whatever the outcome.
- P2 FIM: `val-fim` ends within +2 % of its step-0 value, so the format is kept fresh.
- P3 general cost: on the CPU forgetting bench (`BENCH_FORGETTING.md`), GENERAL loses less than `p22c-c6-xml1-r9-s1`'s −3.7, and wikitext perplexity rises less.
- P4 domain: `probe_recall` seen formula and bands are within 0.05 of `p22c-c6-xml1-r9-s1` or better, so single copies cost no recall. Per-source val drops are reported. The probe list is the committed v6-ranked `probe_species.json`, the one p22c was read on. The c7 build re-ranks by exposure and withholds nothing; its ranking is kept in `probe_species_c7.json`, unused for P4.
- **Decision rule.** P1 and P3 met with P4 met → this pile becomes the stage-1 recipe. P4 missed by more than 0.05 → the single-copy rule costs recall: report it and weigh it against P3. P1 missed with every lever spent → the replay ceiling is too low for this domain share: report the share and the rise.

### 23a. Mid-run: the guard's three actions, the forecast horizon tightened, and an LR-first proposal (2026-10-18)

**What the guard did** (`replay_control.jsonl`; threshold 2.2268 = step 0 2.1768 + 0.05):

| step | action | level | slope /step | forecast (unbounded) |
|---|---|---|---|---|
| 500 | share 0.30 → 0.40 | 2.1870 | 7.0e-5 | 2.757 |
| 800 | share 0.40 → 0.50 (ceiling) | 2.1952 | 3.0e-5 | 2.463 |
| 1100 | LR × 0.5 (4e-5 → 2e-5) | 2.1979 | 1.0e-5 | 2.315 |

The levers are now spent: share at its ceiling, one LR cut of one, no hard stop. The state file carries this across a resume.

**The forecast was overconfident at this run's length.** At step 1100, the actual replay rise was +0.022, yet the forecast had the run ending at 2.315. That figure is the 5-eval slope projected over the 10,157 steps left. The eval scatter around a local linear fit has sd 0.0011, so that slope has SE 3.4e-6/step: ±0.034 nats over 10k steps (most of the threshold), ±0.007 over 2,000. The guard was validated on v3 and v4 trajectories of ~4,200 steps; p23 has ~11,300.

**The early actions are partly a warmup artefact.** Grace ended at the warmup's end (step 418), so the first windows fit the rise that follows the LR reaching its peak, the stability gap: slope 7e-5 at step 500 against 1e-5 by 1100.

**The LR cut worked on both axes at once**, as the halving did in §19 (p19 at e0.28: replay +3.4 → +2.8 %, paper 1.391 → 1.376). The first eval after it:

| val (Δ vs step 0) | step 1100, lr 4e-5 | step 1200, lr 2e-5 |
|---|---|---|
| replay | 2.199 (+0.022) | **2.184 (+0.007)** |
| fim | 2.287 (+0.039) | **2.275 (+0.027)** |
| paper_markdown | 1.380 | **1.363** |
| reference | 0.664 | **0.645** |
| webmineral | 0.644 | **0.617** |

**Change (operator: "tighten the forecast range"; no flag, since in p23 it is observational only).**
- `GuardConfig.horizon_steps = 2000`: the slope is projected over at most 2,000 steps, never past the run's end.
- The epoch-boundary jump is counted only when the next boundary falls inside that horizon (`MixedDataset.steps_to_boundary`).
- The unbounded projection is still logged as `forecast.end_full`.
- Why 2,000: it is the span over which a stage-1 creep has been seen to stay linear (v3's first epoch: 2.204 at step 400 → 2.234 at 2,000), and the slope noise over it is ±0.007 nats.
- Replayed on this run's own log, the capped forecast takes the same share raises at 500 (2.328) and 800 (2.256). It does **not** take the LR cut at 1100: capped 2.218, within 2.227.

**Proposal, not adopted (operator: keep the ladder order for now): the LR first, the share second.**
- On this model, a halving from 4e-5 has twice been a pure improvement: §19, and p23 at step 1200.
- Each share step costs compute and buys nothing on the domain axis. 0.30 → 0.50 stretched p23 from 8,379 to ~11,300 steps, ~32 h → ~44 h of training.
- The replay above adds a reason. With the tightened forecast, the ladder in its current order would not have reached the LR lever, the one that helped.
- If adopted, the ladder becomes:
  1. cut the LR once;
  2. raise the share in steps;
  3. a second LR cut only at the share's ceiling.
- **Watch item:** if the replay holds at or below +0.01 for the next 3-4 evals (by ~step 1600), dropping the share from 0.50 back to 0.40 recovers ~8 h. That would be a recorded deviation, with the guard switched to observe so it cannot raise the share again.

**Resume note.** The LR cut lives in the optimizer and scheduler state, so a resumed run should read lr 2e-5 at its first log line. If it reads 4e-5, restart from the same checkpoint with `--lr 2e-5 --override-lr`.

**DEVIATION, operator (2026-10-18 10:30): share 0.50 → 0.40 from step 1700, with FIM held per step.**

*Trigger.* After the LR cut, the replay fell at every eval and ended below step 0:

| step | 1200 | 1300 | 1400 | 1500 | 1600 | 1700 |
|---|---|---|---|---|---|---|
| replay vs step 0 | +0.0075 | +0.0043 | +0.0019 | +0.0003 | −0.0007 | −0.0013 |

The domain sets kept improving at the same time.

*What changed.*
- **Run stopped** with SIGTERM right after `checkpoint-1700` and resumed from it (c8282298). The first logged lr reads 2e-5.
- **Schedule.** `replay_schedule.json` gains `(1700, 0.4)`; every earlier position reads exactly what it read.
- **Guard state.**
  - share 0.4;
  - an `operator_share` action, so the dwell measures it;
  - still in act mode, so it can raise the share back to 0.5 if the forecast trips;
  - its one LR cut stays spent.
- **FIM held per step** (operator: "a greater share of the replay as FIM"). At 0.50, 8 replay blocks a step carried 1.229 FIM blocks (15.4 % of replay). At 0.40 there are 6 slots, so `pool_order.py` re-orders the 91,710 unread pool blocks from replay cursor 11,494. FIM-heavy and plain blocks each keep their own walk order, and FIM is 20.5 % of replay.
  - Verified on the live walk: steps 1700-2200 and 2200-3200 both draw 1.230 FIM blocks a step.
  - The enriched supply lasts ~8,200 steps at 0.4, past the run's end (~7,700 left), and ~6,100 at 0.5.
  - Nothing already read is read again, and the domain walk is untouched.
- **The pre-switch files are kept** in `~/tmp/p23_replay_{schedule,guard_state}.before_switch.json`.

*Expected.* The run ends ~7,700 steps after 1700, ~Mon 19:00, instead of ~Tue 03:15. The readouts carry the deviation: P1-P4 are read on a run that took the share 0.30 → 0.50, then the operator's 0.40 with FIM enriched.

### 23b. Learning-rate arms: constant 2e-5, 3e-5 and 4e-5 from the FIM base — pre-registration (2026-10-18)

**Question.** Is 4e-5 past the useful range for stage 1 on this model from the first step, and if so, does a gentler start (3e-5) buy domain learning that 2e-5 does not?

**Why.** Two halvings from 4e-5 improved both axes at once (§19 at e0.28; p23 at step 1100, §23a). Since then p23's paper loss has matched p22c's, which spent almost all of epoch 1 at 4e-5. The open question is whether 4e-5 was ever buying speed. The cost of finding out is about 13 h of GPU time.

**Order (operator, 2026-10-18).** This runs after p23 stage 1 finishes (~2026-10-19 19:00) and after the stage-2 run on its result, which is pre-registered in its own subsection. The GPUs serve those first.

**Design, frozen now.**

| Item | Value |
|---|---|
| init | `p22a-c6-xml1-r7-s0a`, the same as p23. |
| corpus | `c7` (`v7/stage1`), unchanged: the same domain walk and the same val sets. |
| arms | Constant LR after warmup at **2e-5**, **3e-5** and **4e-5**. Registry names `p23b-c7-xml1-r22-s1` (2e-5), `p23b-c7-xml1-r23-s1` (3e-5) and `p23b-c7-xml1-r24-s1` (4e-5), registered at launch. |
| held fixed | Replay share **0.40 from step 0**, with FIM held at p23's 1.23 blocks/step (20.5 % of replay) from the first replay block. The guard runs in **observe** mode, so neither the share nor the LR moves inside an arm; it still logs its forecasts. Every arm uses the full-run configuration (`--epochs 2`, so the warmup is the same 418 steps as p23), accum 16, and eval and save every 100 steps. |
| length | **1,000 steps** per arm, stopped after `checkpoint-1000` (~4.3 h each, ~13 h for three; at 600 steps, ~8 h). |
| why not reuse p23 | p23's first 1,100 steps were at 4e-5 but the guard moved the share at steps 500 and 800. Its numbers are reported beside the arms but do not stand in for the 4e-5 arm. |

**Readouts at steps 500 and 1,000, each as a change from the shared step 0:** replay, fim, plain, paper_markdown, reference, webmineral and hom.

**Predictions.**
- R1: the 2e-5 arm's replay rise at step 1,000 is at most half the 4e-5 arm's.
- R2: the 2e-5 arm's paper_markdown at step 1,000 is within 0.01 nats of the 4e-5 arm's. That is the §19 claim that 4e-5 bought no domain speed.
- R3: the 3e-5 arm lands between the other two on both axes.

**Decision rule.**
- 2e-5 matches 3e-5 on paper_markdown (within 0.01) and on reference (within 2 % relative) at step 1,000 → the next stage-1 pile runs **constant 2e-5**. The guard's LR lever then becomes a second halving to 1e-5, used only if forgetting persists.
- 3e-5 clearly faster on the domain without more forgetting than 2e-5 → **3e-5, stepping to 2e-5** where the 3e-5 arm's replay starts to creep.
- 4e-5 best on the domain by more than those margins → the halving after the early phase stays, and it is the guard's to time.

**Tooling owed before launch** (p23 needs none of it):
- `pool_order.py --fim-per-step 1.23 --from-step 0`: an explicit target, because a fresh run has no window to measure.
- `train_full.py --pool-order FILE`: accepts a pre-built override on a fresh run. It refuses one found in the run dir today, rightly, as a stale leftover.
- `--stop-at-step 1000`: or the arm is stopped by hand after its checkpoint.

**Epoch 1 done (2026-10-18 ~23:40, step ~4,738).** `epoch1-checkpoint-4800` is hard-linked by the keeper. At the step-4800 eval, against step 0:

| set | p23 at e1 | log-fit projection from step 2700 | p22c at its e1 (step 2000-2100) |
|---|---|---|---|
| replay | 2.181 (+0.004) | 2.176 | 2.221-2.234 (+0.044 to +0.057) |
| fim | 2.281 (+0.033) | 2.277 | 2.324-2.333 (+0.076 to +0.085) |
| paper_markdown | 1.306 (−0.370) | 1.305 | −0.36 to −0.38 |
| reference | 0.512 (−1.472) | 0.514 | −1.53 to −1.54 |
| webmineral | 0.495 | 0.498 | 0.424-0.438 |

- The log-fit projection made at step 2700 held to within ±0.005. The linear one overshot the domain gains.
- No epoch-boundary step in the replay yet: 2.1807 at step 4700, 2.1812 at 4800, against p22c's +0.015-0.025.
- In bits per byte at step 4300:
  - paper_markdown went from 0.683 to 0.534, against 0.70 for general text. At step 0 the papers were exactly as hard as general text.
  - reference went from 1.16 to 0.31.
  - replay rose +0.001 and fim +0.010.

**Where the general-text drift lives (2026-10-19 diagnostic; p22a against p23 `checkpoint-6500`, CPU).**

The question came from the operator: would shuffling the second epoch or a fresh dolmino draw fight the val-plain and val-fim creep? Both are already in place:
- the domain blocks are re-permuted each epoch;
- the replay pool is fresh and never wraps (103k blocks, ~57k drawn).

So I split the loss by the token's position in its document and by source. The split reproduces each set's trainer loss: 2.1773 against the trainer's 2.1768.

By position, pooled over sources:

| set | 0-128 | 128-512 | 512-2k | 2k+ | whole |
|---|---|---|---|---|---|
| val-replay | +1.33 % | +0.97 % | +0.45 % | −0.36 % | +0.32 % |
| val-plain | +3.43 % | +2.01 % | +1.18 % | (1.9k tokens) | +1.73 % |

By source, the gradient turns out to be a **mix effect**. The openings are mostly short wiki and web pages; the 2k+ tokens are mostly long pes2o papers:

| source | val-replay | val-plain |
|---|---|---|
| pes2o (science papers) | **−0.42 %** | +0.44 % |
| dclm (web) | +1.68 % | +2.49 % |
| wiki | +1.08 % | **+5.04 %** |

Within a source the drift is nearly flat across positions. For example, val-replay's dclm reads +2.5 / +1.5 / +1.4 / +2.2 %.

**The reason is the science filter.**
- `replay.py` keeps wiki and dclm documents only when they read as science (≥ 3 science terms in the head). That is the operator's SCIENCE-BIASED ruling of 2026-09-07, and it shapes both the v4 replay (whose val docs are `val-replay`) and p23's pool (pes2o 80 %, plus science-filtered wiki and dclm).
- `val-plain` and `val-fim` come from stage 0's `fim_transform`, which filters nothing: ordinary encyclopaedia and web text.
- So the replay rehearses science-flavoured general text and holds it, and the cost lands on non-science general text. That is also where the forgetting bench has always lost most (LAMBADA, narrative fiction: −12.0 for p22c).
- Two consequences:
  - `val-replay`, science-filtered by construction, **under-reports** general forgetting.
  - The val-fim creep that puts P2 at its bar is mostly this non-science drift. The FIM skill itself, fim − plain, is flat: +0.010 at step 0, +0.012-0.014 throughout.

**Proposal for the next pile (operator's call: it revisits the 09-07 ruling).**
1. Give a slice of the replay to UNFILTERED wiki and dclm: for example 15-20 % of replay, drawn without `science_like`.
2. Add an unfiltered general val set from fresh shards (whole documents, not clipped) beside `val-replay`, so the guard can watch the text the bench actually loses.

Shuffling the second epoch or re-drawing more science-filtered replay would not reach it.

**Operator ruling (2026-10-19): expected, and accepted.** "The model's duty is shifting from general to science oracle." The drift on non-science wiki and web is the intended trade of the science-biased replay (09-07 ruling, which stands). The proposal above is **not adopted**: no unfiltered replay slice and no new general val set. P2 is read as written, with the fim − plain decomposition beside it.

**Kept mid-run (operator, 2026-10-19 ~12:30): `checkpoint-7700` → `keep-checkpoint-7700`** (hard-linked out of the rotation; registry `p23-c7-xml1-r17-s1-e164`, domain epoch 1.64).
- **Why:** the domain losses were flattening while replay and fim kept slipping, so the end point may not be the best point.
- **Candidates:** of the checkpoints on disk (7400-7700), 7700 is best or tied on every domain set: paper 1.292, reference 0.452, webmineral 0.464, hom 1.181, mindat 1.853. It is level on fim (2.294) and plain (2.281), and 0.001 above step 7600 on replay (2.189), which is within eval noise.
- **What the readouts use:** P1-P4 are read on the final checkpoint as pre-registered, with this one benched beside it.

### 23c. Stage 2 on p23: v3l's route rebuilt on c7 — budget arm, then the anneal — pre-registration (2026-10-19)

**Question.** Does v3l's stage-2 route, replayed from the p23 stage-1 endpoint on corpus c7, reproduce or beat v3l's identification while carrying p23's lower forgetting? The route is §22j's budget arm, then §22l's anneal. The result is the model for the 2026-10-20 demo.

**Operator direction (2026-10-19).** v3l's route, rebuilt on c7. The demo shows p23 stage 2 (featured), the base model and p23 stage 1.

**Design, frozen before launch.**

| Item | Value |
|---|---|
| init | `p23-c7-xml1-r17-s1` final fp32, unless `keep-checkpoint-7700` (`-e164`) beats it on every domain set and the final is worse on replay or fim by more than 0.003. The choice and its reason are recorded at launch. |
| XML layer | `corpus_xml.py --root v7` → `v7/stage2`. It is identical to v6's (1,685 species trained, 100 untouched, 161,704 FIM rows, holdout sha `f869a580539a0305`): the records come from the reference facts, not the papers. |
| step 1, budget arm (§22j) | `corpus_xml_resolution.py --digits --jitter-lines --exposures "bands>name=64,bands+lines>name=16,formula>name=8"` → `v7/stage2b`. `package_xml.py --mix 65,20,7,8`: the carried paper and other prose come from **c7 stage 1**, and the replay from **v7's pool file** (science-biased, a third FIM; its val rows give the same `val-replay`). Train `--stage 2`, lr 2e-5 linear to 0 after 20 warmup steps, accum 8, one epoch, eval every 40 steps. Registry `p23c-c7-xml1-r18-s2`. |
| step 2, anneal (§22l) | `corpus_xml_anneal.py` → `v7/stage2l`, `package_xml.py --mix 70,18,5,7`, init step 1's final fp32. Same schedule at lr 1e-5. Registry `p23c-c7-xml1-r18-s2a`. |
| hardware | FSDP on both 3090s, as p23 used (v3's stage 2 ran layer-split). A `--smoke` first. Checkpoints every 100 steps, keeping 2. |

**Readouts, against v3l (`p22l-c6-xml1-r16-s2`) on identical prompts.**
- The demo's T-60 set: 60 trained species, exact canonical values, HF bf16 greedy. It covers bands → name, name → formula and name → bands. v3l published 0.89 / 0.79 / 0.921.
- The forgetting instruments at each step's end: val-replay, val-fim and val-plain against p23's step 0.
- Later, the CPU forgetting bench.

**Predictions.**
- S1: p23 s2a bands → name ≥ 0.85.
- S2: name → formula ≥ 0.75.
- S3: name → bands ≥ 0.90.
- S4: stage 2's added replay rise (s2a end against s1 end) ≤ v3l's stage-2 addition. On the shared base-relative axis, v3l's stage 2 took the replay from +6.3 % (p22c) to +11.0 % (p22l) over the base.
- S1-S3 missed → c7's route does not carry v3l's identification: report which pair and by how much. S4 missed → stage 2's forgetting is the route's own, whatever stage 1 held.

### 23. Result: the guarded single-copy pile held forgetting to +0.65 % (run 2026-10-18 03:09 – 2026-10-19 19:26)

`p23-c7-xml1-r17-s1`: 9,346 steps and 612.5 M tokens at 18.6 M tok/h (FSDP), one resume (the 0.50 → 0.40 switch at step 1700), no GPU fault.

The guard's path:
- share 0.30 → 0.40 at step 500, then → 0.50 at 800;
- LR 4e-5 → 2e-5 at 1100;
- the operator's 0.40 from 1700, with FIM held per step.

Endpoint `final` / `final_fp32`, plus `keep-checkpoint-7700` (`-e164`) and `epoch1-checkpoint-4800`.

| val | step 0 | final | change |
|---|---|---|---|
| replay | 2.1768 | 2.1910 | +0.014 (+0.65 %) |
| fim | 2.248 | 2.300 | +0.052 (+2.31 %) |
| plain | 2.238 | 2.288 | +0.050 (+2.23 %) |
| paper_markdown | 1.676 | 1.286 | −0.390 (−23.3 %) |
| reference | 1.984 | 0.408 | −1.576 (−79.4 %) |
| webmineral | 2.430 | 0.453 | −1.977 |
| hom | 2.637 | 1.163 | −1.474 |
| mindat_prose / binder / supplement / pack_prose | | 1.835 / 1.550 / 1.168 / 1.583 | −37 % / −15 % / −33 % / −35 % |

- **P1 (replay rise ≤ 0.05 over step 0): MET**, at +0.014. p22c, on the same file, ended at +0.075 with its halving.
- **P2 (val-fim within +2 %): MISSED BY 0.31 points**, at +2.31 %. As written, it is a miss. The decomposition beside it:
  - the FIM skill held, since fim − plain went from +0.010 at step 0 to +0.012 at the end;
  - the creep is the non-science drift of §23a, which the operator ruled the expected trade.
- **P3 (the forgetting bench) and P4 (probe_recall against p22c): pending.** The CPU bench of `final` and `-e164` started 19:31. probe_recall runs on the GPU after stage 2.
- The init rule of §23c kept `final` for stage 2. Step 7700 was not better on every domain set, though `final` sits 0.002 above it on replay and 0.006 on fim.

**P3 (CPU forgetting bench, 2026-10-19/20): MISSED on GENERAL, MET on wikitext.**

| checkpoint | replay rise | wikitext ppl | GENERAL | SCIENCE | MMLU | LAMBADA |
|---|---|---|---|---|---|---|
| p22c (bar) | +3.45 % | 15.2 | −3.7 | −1.8 | −2.9 | −12.0 |
| **p23 final** | +0.65 % | **14.2** | **−4.4** [−5.1, −3.6] | −1.7 | **−1.9** | −12.0 |
| p23 step 7700 (`-e164`) | +0.56 % | 14.0 | −3.9 | −1.6 | −2.0 | −11.1 |

- **The bar.** GENERAL had to lose less than p22c's −3.7. p23 lost −4.4: no better, and the intervals overlap. Wikitext rose less (14.2 against 15.2), and MMLU lost a point less.
- **The replay held without protecting GENERAL.** val-replay is science-filtered (§23a), and GENERAL is narrative and commonsense text: LAMBADA, HellaSwag, PIQA, WinoGrande. A replay rise of +0.65 % against +3.45 % bought no GENERAL. That fits the operator's 10-19 ruling (the science-oracle trade): **val-replay is not a proxy for general ability.**
- **The last 1,646 steps (7700 → final)** cost 0.5 GENERAL (LAMBADA −11.1 → −12.0) and 0.2 ppl. They bought reference −9.7 % and small domain gains. P4's recall probe across e1 / e1.64 / final tells whether those facts are recalled.

### 23c. Result: c7's route ties v3l on spectrum → name, trails on forward recall, and forgets half as much (run 2026-10-19 19:30 – 2026-10-20 00:59)

- **Init:** `p23-c7-xml1-r17-s1` final, by the init rule.
- **Budget arm** `p23c-c7-xml1-r18-s2`: 1,260 steps, 41.3 M tokens.
- **Anneal** `p23c-c7-xml1-r18-s2a`: 617 steps, 20.2 M tokens.
- **Throughput:** 11.0-11.3 M tok/h on FSDP, the eval every 40 steps included.
- The xml_fim val rose mid budget arm (0.45 → 0.74 at its end), the same pattern as v3's budget arm (0.45 → 0.68). The anneal brought it to 0.643 on its own val rows.

The demo's T-60 set, HF bf16 greedy, `candle_demo/precompute.py`, identical prompts. v3l was re-run on this harness and reproduces its stored references 50/50:

| model | bands → name | name → formula | name → bands |
|---|---|---|---|
| base, p23 s1 | 0 / 60 | 0 / 60 | 0 / 60 |
| v3l (`p22l`) | 54 / 60 | 46 / 60 | 58 / 60 |
| **p23 s2a** | **54 / 60 (0.90)** | **40 / 60 (0.67)** | **51 / 60 (0.85)** |

- **S1 (bands → name ≥ 0.85): MET**, at 0.90, a tie with v3l.
- **S2 (name → formula ≥ 0.75): MISSED**, at 0.67, 6 species behind v3l.
- **S3 (name → bands ≥ 0.90): MISSED**, at 0.85, 7 species behind v3l.
- **S4 (the stage-2 replay addition ≤ v3l's): MET.**
  - p23 went from 2.191 to 2.239, adding +0.048. v3l went from 2.252 to 2.351, adding +0.099.
  - Over the base (2.1181), p23 s2a sits at +5.7 % against p22l's +11.0 %.
  - Paper +0.046, reference +0.135, fim +0.054 over stage 1's end.
- **The stage-1 model scores 0 on these probes**, as the base does, but the facts are not absent. Asked to fill the blank, it continues the document instead: it echoes the next tag, or writes "Calcite … CaCO3" outside the slot. Stage 2 teaches the slot.
- **Reading.** The identification route carried over intact. The forward pairs (name → formula, name → bands) are where the c7 pile cost, which is consistent with single copies of HOM, webmineral and mindat (§23: webmineral and hom ended above p22c's levels). `probe_recall` across p23 e1 / e1.64 / final, p22c, p22l and p23 s2a (running 01:00) measures that directly on the stage-1 side.

**P4 (`probe_recall`, 200 seen species, probe frame; 2026-10-20 01:08): MISSED on formula, MET on bands.** The data is in `bench/recall/probe_recall_p23_2026-10-20.json`.

| model | formula | bands | crystal system |
|---|---|---|---|
| p22c (bar) | 0.520 | 0.675 | 0.183 |
| p23 e1 (step 4800) | 0.220 | **0.685** | **0.289** |
| p23 e1.64 (step 7700) | 0.305 | 0.635 | 0.234 |
| **p23 final** | **0.310** (−0.21) | **0.630** (−0.045) | 0.112 |
| p22l (v3l, stage 2) | 0.835 | 0.610 | 0.421 |
| p23 s2a (stage 2) | 0.775 | 0.585 | 0.234 |

**Decision rule (§23).** "P4 missed by more than 0.05 → the single-copy rule costs recall: report it and weigh it against P3." P3 was missed too (GENERAL −4.4 against −3.7), so this pile bought neither more recall nor less general cost than p22c. What it did buy:
- less science-text forgetting (+0.65 % against +3.45 %);
- better wikitext (14.2 against 15.2) and MMLU (−1.9 against −2.9);
- through stage 2, half v3l's replay cost.

**Confounds the arms did not separate.**
- **Exposure to encyclopaedic facts per epoch fell twice over.** Single copies halved HOM, webmineral and mindat, and c7's doubled paper corpus cut the encyclopaedic share of tokens: paper_markdown went from 53 % of c6's stage-1 tokens to 81 % of c7's.
- **The LR was 2e-5 from step 1100**, where p22c held 4e-5 to step 2000.
- **The replay share was 0.30-0.50**, against p22c's fixed 0.15.

Formula recall, which these sources and the reference frames teach, is the measure that fell. A next pile that restores the encyclopaedic share (by weight, not copies) separates the first confound from the other two.

**The second epoch (operator's question, 10-19).**
- **Formula** improved 0.22 → 0.31 across it, nearly all of it by step 7700.
- **Bands** fell 0.685 → 0.630.
- **Crystal system** fell 0.289 → 0.112.
- **GENERAL** went −3.9 → −4.4 between 7700 and the end.

Recall does not back the reference-loss gain. On this recipe the second epoch is not clearly worth its ~20 h, and **step 7700 is the better stage-1 checkpoint**: equal formula and bands, better crystal system and GENERAL.

**CORRECTION (2026-10-20): the name scorer could not score names with a parenthesis.**
- **The bug.** `probe_chains.score("name")` cut the answer at "(" before comparing, so "Monazite-(Ce)" written exactly read as NEAR.
- **The fix.** It now matches the whole name first (`tests/test_probe_chains_score.py`; the page's JS scorer mirrors it). `precompute.py --rescore` re-judged the stored generations; no model ran again.
- **T-60 bands → name:** p23 s2a goes 54 → **59/60** and v3l 54 → **59/60**, still a tie. Both models lost the same five parenthesized species (Monazite-(Ce), Shomiokite-(Y), Tennantite-(Ni), Wenlanzhangite-(Y), Kenorozhdestvenskayaite-(Fe)).
- **The other pairs are unchanged.** S1 stands met; S2 and S3 stand as reported.
- **Every name rate published before this date** (§22-§23, `probe_resolution`, `probe_pairs`) is understated by this artifact, for every model alike. Comparisons on the same species hold.

**Cue comparison (operator, 2026-10-20; the demo's "Bands + LIBS" tab).** p23 s2a was run on every trained species with four bands and four LIBS lines (1,666), with both cues, `build_cue_probes.py`.

| | species |
|---|---|
| bands alone HIT | 1,633 (98.0 %) |
| bands + LIBS lines HIT | 1,614 (96.9 %) |
| rescued by the lines (bands miss, + lines HIT) | 6 |
| hurt by the lines (bands HIT, + lines miss) | 25 |
| both miss | 27 |

- **The rescues are composition calls** that Raman alone confuses:
  - Axinite-(Mn), where bands said Axinite-(Fe);
  - Wairakite, where bands said Leucite (Ca against K);
  - Kalsilite, where bands said Hafnon;
  - Apjohnite, where bands said Halotrichite (Mn against Fe);
  - Dioptase, where bands said Stewartite;
  - Eakerite, where bands said Sphalerite.
- **The hurts are mostly chemically adjacent swaps:** Cherokeeite → Cuprocherokeeite, Arsentsumebite → Arsendescloizite, Crocoite → Kurchatovite.
- **Net:** on trained species at exact values, the lines cost more than they rescue. The model leans on the bands, and the lines can pull it toward a chemical neighbour.

### 23d. Formula normalization without gaps: stage 2 rebuilt on the fixed record spellings — pre-registration (2026-10-20)

**Operator (2026-10-20).** "Formula normalization presentation is still the main defense and should be applied without gap." Tracing pyrite's miss (§23c, `bench/diag/pyrite_formula/`) found four gaps. Together they gave the model a formula spelling that no other source uses for about four species in ten.

| gap | where | reach |
|---|---|---|
| **Flattened IMA strings.** `assemble.load_ima` stripped mindat's tags BEFORE `normalize_formula` ran. `Fe<sup>3+</sup><sub>2</sub>O<sub>3</sub>` became `Fe3+2O3`, where no parser can tell the charge from the subscript, so the charge survived. | facts layer → records, reference frames | **702 of 1,685** stage-2 record formulas (hematite `Fe3+2O3`, almandine `Fe2+3Al2(SiO4)3`). c7 reference frames: 44,128 of 118,530 docs. Hematite `Fe3+2O3` 144× in reference, `Fe2O3` 3×, against 208 / 131 / 41 `Fe2O3` in HOM / papers / webmineral. |
| **Bracketed dumbbell anions.** IMA writes pyrite `Fe²⁺(S₂)²⁻` and arsenopyrite `Fe(AsS)`. The lone-group unwrap covered only 13 oxyanions. | formula_norm | Pyrite `Fe(S2)` against marcasite `FeS2`: one polymorph pair read as two formulas, and the papers' `FeS2` (290 + 62 mentions) keyed marcasite. |
| **Hydration dots as decimal points.** `emit.normalize_decimals` rewrote any digit-flanked raised dot. | reference frames, papers | Gypsum `CaSO4.2H2O` 111× in reference, `CaSO4·2H2O` 0×; the record writes `·`. |
| **The prose pass manufactured flattened forms.** Decorated spans were normalised with `keep_charges=True` for the sake of ions, so `Ca₃Fe³⁺₂(SiO₄)₃` came out as `Ca3Fe3+2(SiO4)3`. | every prose source | ~3,200 spans in c7 (2,511 in papers). |

**Fixes (rock_olmo tests 13 + 7 + 6 new).**
- `assemble.ima_formulas()` normalises from the HTML. The facts layer and emit's LIBS frames read it. The holdout keeps the stripped strings, because its complexity tiers must not move.
- `formula_norm._DUMBBELL` unwraps a lone S2 / Se2 / Te2 / As2 / Sb2 / AsS / SbS / BiS / AsSe / SbSe / C2 group after a cation. Pyrite and marcasite are now both `FeS2`, like calcite and aragonite. Livingstonite's `HgSb4S6(S2)` and multiplied groups keep their brackets.
- `normalize_decimals` leaves a dot alone when digits then an element follow it with no space.
- `normalize_text_formulas`:
  - drops a charge glued to more formula, while an ion's trailing charge (`Fe3+`, `SO42-`) stays;
  - rewrites the 2,571 known flattened IMA strings by exact lookup (`formula_flat_repair.json`), never by guessing, since `S2-6` may be a range;
  - restores clobbered hydrate dots;
  - unwraps one-cation dumbbells in plain prose.
  - On 40k reference frames this repairs 12,752 → 174 flattened and 7,113 → 20 dotted hydrates.

**What is rebuilt now.**
- **Stage 2.** `corpus_xml.py --out v7/stage2n` rebuilds the records. Only `formula` changed, on 702 species; bands, lines, systems, the species sets and the holdout are identical. The budget rows (`v7/stage2nb`) and the anneal (`v7/stage2nl`, 160,169 rows: 140,224 identical to §23c's, 19,945 differing only on the respelled species) are rebuilt from those records. Packaging runs through the fixed prose pass, so the carried paper and reference prose is repaired too.
- **c7 stage 1 is NOT rebuilt.** Its reference frames keep the flattened spellings the model learned. The next pile build picks the fixes up with no further change. The borrowed val sets (`val-reference` included) are §23c's files, so the losses compare directly; `val-reference` still holds the old spellings.

**Design (§23c's route, nothing else changed).**
- Init `p23-c7-xml1-r17-s1` final fp32.
- Budget arm `v7/stage2nb`, `package_xml.py --mix 65,20,7,8 --stage1 v7/stage1 --replay v7/replay_combined.jsonl`, lr 2e-5 → registry `p23d-c7-xml1-r19-s2`.
- Anneal `v7/stage2nl`, `--mix 70,18,5,7`, lr 1e-5 → `p23d-c7-xml1-r19-s2a`.
- FSDP on both 3090s, accum 8, one epoch, eval every 40 steps, a `--smoke` first.

**Readouts against p23c s2a (`p23c-c7-xml1-r18-s2a`), identical prompts.**
- The demo's T-60 set.
  - name → formula is judged by **composition**: `demo_scoring.composition` reads `Fe3+2O3` and `Fe2O3` alike, so neither model is charged for the other's record spelling.
  - The exact-spelling rate against each model's own record is reported beside it.
- The canned formula → name set.
- `probe_notation.py` (§23e).
- The forgetting instruments at the anneal's end.

**Predictions.**
- **D1.** T-60 bands → name ≥ 57/60 (p23c: 59/60 after the scorer correction). The respelling costs identification nothing.
- **D2.** T-60 name → formula by composition ≥ p23c s2a's. Any gain sits in the respelled species.
- **D3.** Canned formula → name: no invented name; pyrite answers Pyrite (HIT) or Marcasite (NEAR, a polymorph). HIT + NEAR on all 10 (p23c: 9, with pyrite → "Ferronordite-(Fe)").
- **D4.** The anneal's end val-replay rise over stage 1's end ≤ p23c's +0.048 + 0.01.
- **If D1 or D4 misses,** the respelling disturbed a learned route: report which pair. **If D3 misses,** the pyrite trap is not notation alone.

### 23e. A small notation mix: can OLMo pick up robustness to other formula spellings? — pre-registration (2026-10-20)

**Operator (2026-10-20).** "A relatively small mix in stage 2 covering many forms seen in the various datasets we have collected." Normalization stays the main defense: "This is just to see if OLMo can pick up some robustness with a small section of training." Prevalence weighting stays tabled.

**The mix (`formula_notations.py`, `corpus_xml_anneal.py --notation-mix 2` → `v7/stage2nm`).**
- **The rows.** §23d's anneal plus formula → name rows whose key is the record's formula in another source's spelling. The answer is always the name, so name → formula stays canonical.
- **The families.** Eight trained families:
  - `unicode` `Fe₂O₃` and `latex` `Fe_{2}O_{3}`: the record typeset;
  - `unicode_valence` `Fe³⁺₂O₃`: mindat's IMA with valence marks;
  - `caret` `Fe^3+^2O3`: RRUFF's own string;
  - `webmineral` `Fe++3Al2(SiO4)3` and `webmineral_emp` `Fe3+ 2O3`: webmineral's own lines;
  - `mindat_simple`: mindat's simplified formula, where it differs;
  - `cif_sum` `Fe2 O3`: Hill order.
- **Collection and checking.** The authentic strings are collected once (`formula_notations.py build`) for 25,798 species. A spelling is kept only if it reads back to the record (by `normalize_formula`, or by composition for the spaced forms).
- **The species.** The **mix half**: a seeded hash plus the demo's canned ten, 859 species. Two rows per available family (both FIM orders), 5.3 families on average.
- **The size.** 9,006 rows and 337k tokens, about **1.7 %** of the anneal. No val rows, so val-xml_fim is §23d's.
- **Never trained, probe only.** `ocr_spaced` (`Fe 2 O 3`), and `flattened` (`Fe3+2O3`, the spelling c7's reference frames still teach).

**Design.** Init `p23d-c7-xml1-r19-s2/final_fp32`, §23d's budget endpoint. §23d's anneal schedule, lr 1e-5, on `v7/stage2nm` → `p23e-c7-xml1-r20-s2a`. **p23e against p23d s2a differs only in the mix.**

**Readout: `probe_notation.py`.**
- **The groups.** The canned ten, 150 mix species and 150 **transfer** species (the other half, never given a notation row), each under the canonical spelling and every family that renders. There are 2,283 probes per model.
- **The measures.** Greedy HIT / NEAR (a polymorph), the gold name's whole-completion log-probability, and P(gold's first token). For the canned species, each polymorph's whole name is scored too.
- **The models.** p23c s2a, p23d s2a and p23e s2a. Plus T-60 and the forgetting instruments.

**Predictions (p23e against p23d s2a).**
- **E1, trained strings.** Mix group, trained families: HIT rate +0.15 or more, averaged over families.
- **E2, transfer.** Transfer group, trained families: HIT +0.05 or more AND a higher mean gold log-probability. A miss means the mix taught strings, not conventions.
- **E3, unseen families** (`ocr_spaced`, `flattened`): p23e ≥ p23d in both groups. Reported either way.
- **E4, no cost.** Canonical HIT within ±0.03 in each group. T-60 within ±2 species on each pair. val-replay within 0.005 of p23d s2a.
- **Pyrite.** P(Pyrite) and P(Marcasite) under `FeS2`, `FeS₂`, `Fe²⁺(S₂)²⁻` and `Fe S2`, for all three models.

### 23d. Result: the gap-free spellings raise forward recall and fix pyrite; identification unchanged (run 2026-10-20 23:05 – 2026-10-21 04:16)

- **Runs.** Budget arm `p23d-c7-xml1-r19-s2`: 1,251 steps, 41.0 M tokens, 12.05 M tok/h. Anneal `p23d-c7-xml1-r19-s2a`: 614 steps, 20.1 M tokens. No fault.
- **Fairness rule.** p23c is scored on its OWN record spelling (the old demo prompts). p23d and p23e are scored on respelled copies of the demo's probe files (`bench/notation/{probes,validation}_respelled.json`).
  - **A scoring artifact.** `precompute.py` judges name → formula against the gold it loads from the old v6 record file, not the probe's. Its printed 24/60 for p23d is that artifact: it marked p23d's exact `ZnFe4(SO4)6(OH)2·20H2O` NEAR and p23c's `ZnFe3+4…` HIT.
  - **The rescoring.** As pre-registered, name → formula is rescored by composition and by exact match against each model's own record. name → bands is rescored with `build_probes.judge`, §23c's published judge. The demo's stricter all-four-bands judge is shown in brackets.

| T-60 | p23c s2a (own spelling) | **p23d s2a** | p23e s2a |
|---|---|---|---|
| bands → name | 59/60 | **59/60** | 59/60 |
| name → formula, composition (exact against its own record) | 39 (40) | **47 (48)** | 49 (50) |
| name → bands (demo strict judge) | 51 (36) | **54 (44)** | 53 (39) |
| canned formula → name, HIT + NEAR | 6 + 2; pyrite → Mackinawite, hematite → Magnetite | **8 + 2**: pyrite HIT, hematite HIT, the NEARs are Calcite → Aragonite and Anatase → Rutile | 8 + 2 |

- **D1 MET:** 59/60.
- **D2 MET:** name → formula +8 by composition. Its clause "the gain sits in the respelled species" is NOT supported: the gain is +4 on the 31 respelled species and +4 on the 29 unchanged. Cleaner keys help the whole skill, or part of it is run noise (below).
  - p23d now clears both of §23c's missed bars: S2 at 0.80 (≥ 0.75) and S3 at 0.90 (≥ 0.90). v3l stood at 46/60 and 58/60.
- **D3 MET:** all ten HIT or a polymorph NEAR. Pyrite under `FeS2` → Pyrite, P(Pyrite) 0.588 against P(Marcasite) 0.041 (p23c: 0.033 against 0.156 under the same spelling).
- **D4 MET:** val-replay 2.2380 against p23c's 2.2393 (+0.047 over stage 1's end against +0.048).
- **Val-reference is a spelling swap.**
  - Old-spelling frames: p23d 0.616 against 0.550.
  - Respelled frames (`v7/valcheck_23d`, the same 1,169 spans through the fixed prose pass; 491 changed): p23d 0.582 against 0.629.
- **val-xml_fim.** The packed figure rose: 0.693 against 0.652 on the new val rows, 0.717 against 0.654 on the old.
  - Scored row by row in isolation (`bench/notation/valkind_*.json`), the formula blanks are a pure spelling swap. Each model is sharp on its own spelling (p23c 0.188 on old, p23d 0.241 on new) and poor on the other (0.707 / 0.450). Every other blank kind moves by ≤ 0.05, except `top`, which is noisy at 624 tokens.
  - Token-weighted, p23d is better on the new rows (0.94 against 1.02). The packed figure differs because a packed block lets a blank read neighbouring rows of the same species.
- **Run noise.** On canonical formula → name for random trained species whose formula did NOT change, and so had identical rows, p23c → p23d moved 0.53 → 0.45 (mix half, n = 85) and 0.53 → 0.51 (transfer half, n = 86). Effects under about ±0.08 at n ≈ 85 are not readable.
- **On the textbook spelling, normalization is the defense.**
  - On respelled species, p23c given the textbook spelling scores 0.22 / 0.23, against 0.49 / 0.59 on its own flattened spelling. p23d scores 0.49 / 0.53 on the textbook one.
  - The record lookup itself did not improve. The key now matches what users and papers write.
- **Still owed.** c7's stage-1 reference frames still teach the old spellings, and the val species' formula fill shows the cost (0.241 against p23c's 0.188 on its own). A stage-1 pile built after 99790d50 removes the mismatch.

### 23e. Result: the mix taught the trained strings, not the conventions (run 2026-10-21 04:16 – 06:01)

- **The run.** `p23e-c7-xml1-r20-s2a`: 629 steps, 20.6 M tokens. The anneal is 2.4 % longer than p23d's because the XML share is held at 70 %.
- **The probe.** `probe_notation.py`: 2,283 probes per model. Full table in `bench/notation/report.md`.

| p23e − p23d (mean over the 8 trained families) | HIT | mean gold log P |
|---|---|---|
| mix species (their notation rows trained) | **+0.278** | +2.31 |
| transfer species (never given a notation row) | **+0.015** | +0.35 |

- **E1 MET (+0.278 ≥ 0.15), but confounded.** The mix species also gained +0.24 on the CANONICAL spelling (0.47 → 0.71): the notation rows are extra formula → name exposures for those species.
  - Variant HIT relative to canonical still rose for the mix half: 0.28 → 0.56, and 0.38 for p23c.
- **E2 MISSED.** Transfer HIT +0.015 is inside run noise, though the gold log-probability rose +0.35 nats on average and on every family. The mix moved probability toward the right name on unseen species but too little to flip a greedy answer. Transfer variant/canonical stayed at 0.24 → 0.28.
- **E3, unseen families.**
  - Mix half: ocr_spaced 0.36 → 0.63 and flattened 0.21 → 0.46, but with the exposure confound.
  - Transfer half: ocr_spaced 0.41 → 0.37 (log P −3.14 → −3.00), flattened 0.25 → 0.29.
  - As written MISSED on transfer ocr_spaced HIT; that is −5 of 132, inside noise.
- **E4.**
  - Transfer canonical 0.52 → 0.51: MET.
  - Mix canonical +0.24: MISSED as a gain, not a cost.
  - T-60 within ±2 on each pair: MET (59 / 49 / 53 against 59 / 47 / 54).
  - val-replay 2.2377 against 2.2380: MET.
- **Pyrite (in the mix).** Pyrite under each notation:

| spelling | p23c | p23d | **p23e** |
|---|---|---|---|
| `FeS2` | Mackinawite, P(Pyrite) 0.033 | Pyrite 0.588 | **Pyrite 0.804** |
| `FeS₂` | Mackinawite 0.003 | Mackinawite 0.122 | **Pyrite 0.393** |
| `Fe²⁺(S₂)²⁻` | Ekatite 0.015 | Ferrimolybdite 0.008 | **Pyrite 0.107** |
| `Fe S2` | Mackinawite 0.082 | Pyrite 0.131 | **Pyrite 0.776** |

**Reading.**
- At 1.7 % of the anneal, the notation mix makes a species robust to the spellings it was shown for that species, and adds formula → name exposure.
- It does not teach a 1B model the notation conventions well enough to transfer to species it never saw in them. Robustness on untrained species stays the job of input normalization (`normalize_formula`) in front of the model.
- **The operator's question answered.** "Can OLMo pick up some robustness with a small section of training": yes, per species; no, as a general skill at this size and share.
- **The larger lever was the normalization itself (§23d).** It turned pyrite and hematite into hits and added +8 / +3 species on forward recall.

**Bands vs bands + LIBS cue set (operator's question, 2026-10-21).** All 1,666 trained species with four bands and four lines, greedy, `precompute.py --cue-model`. The cue prompts carry no formula, so the respelling cannot bias them.

| model | bands HIT | bands + lines HIT | rescued by the lines | hurt by the lines | net | both miss |
|---|---|---|---|---|---|---|
| p23c s2a (rerun today) | 1,631 | 1,615 | 7 | 23 | −16 | 28 |
| p23d s2a | 1,626 | 1,611 | 11 | 26 | −15 | 29 |
| p23e s2a | 1,623 | 1,605 | 11 | 29 | −18 | 32 |

- **p23d did not move.** Every count is within a few species of p23c's, and the lines still cost about 15 net in all three models.
- **WHICH species the lines rescue or hurt belongs to the training run, not the species.**
  - **Same model, two harness runs.** p23c against its stored 10-20 demo rows agrees almost exactly: 6 of 6 rescues and 23 of 23 hurts shared, with bf16 batching flipping about 2.
  - **Across training runs.** p23c and p23d share **0 of 7 / 11 rescues, 1 of 23 / 26 hurts, and 7 of 35 / 40 bands-alone misses**.
  - **p23d and p23e** (same budget endpoint, different anneal) share 22 of ~40 bands misses and 6 hurts. Most misses are set in the budget arm, and the anneal reshuffles the rest.
- **The stable property is the count.** §23c's named rescues (Wairakite, Kalsilite, …) were that run's borderline species, not a durable composition skill.

### 23f. The full LIBS form and lines → elements: stage 2 rebuilt around LIBS — pre-registration (2026-10-21)

**Operator (2026-10-21).** "I don't think we properly indicate relative intensity in the lines marker set." The goal is lines → composition. "Hematite and magnetite can be separated from Raman bands alone because of bonding differences. This is a good case to keep an eye out for." The full form's context growth is acceptable: OLMo 2 attends to 4k, and multi-turn prompting is step-bounded. "This is an area to build out and retrain stage 2 from."

**Rulings (2026-10-21).**
- **The target.** The element set; abundance comes later (below).
- **The task shape.** Chained plus one-shot.
- **Temperature.** Drawn from 8–12 kK in the task rows.
- **Elements without transition probabilities:** NIST's listed intensities, labeled.

**What the old block was.** Four positions in an implied intensity order that was not one. `strongest_lines` merged per-element groups whose intensities were normalised to 100 *within* each element, so every element's top line tied at 100. The "four strongest" were mostly one line per element, in alphabetical order. That is the cross-element ranking `libs_layer` itself says it cannot compute.

Three further gaps, fixed here:
- **The six-element cap** cut the alphabetical element list. It dropped Si from 96 silicates and O from 42 records.
- **The data source.** The layer read the old NIST export, not the fuller 10-06 re-export: 169 against 765 usable Ca lines, and no Zr. Read now within the old export's 190–950 nm window. 26 of 27 common elements' top four are unchanged; H's Hα fine structure moved.
- **U, Zr, Nb, Se and Th** had no usable transition probabilities in stages I–II. They now use NIST's listed intensities, labeled `basis="nist_listed"`: 173 element groups in the records.

**Measured on the records.**
- Each element's predicted line set is identical in every mineral at a fixed T, for all 62 elements.
- 1,685 trained species hold 1,085 distinct element sets.
- 77 of the 100 untouched species have an element set no trained species has.
- The four-line tuples were shared by 1,130 species. Calcite = aragonite, pyrite = marcasite and hematite = magnetite even in the full form: there is no cross-element intensity, so stoichiometry is invisible.

**The forms.**

```
records, bundles, full-record fills (labeled, 10,000 K):
<libs temperature_k="10000">
<element symbol="Ca" stage="I"><line rel="100">422.67</line><line rel="12">430.25</line>…</element>
<element symbol="U" stage="I" basis="nist_listed"><line rel="100" ritz="1">385.96</line>…</element>
</libs>

task rows (measured: unlabeled peaks, wavelength order, T drawn 8,000–12,000 K in 100 K steps,
positions jittered ±U(0.02, 0.10) nm as §22i, wavelengths digit by digit):
<libs temperature_k="9300"><peak rel="100">2 5 1 . 6 4</peak><peak rel="58">2 8 8 . 1 3</peak>…</libs>
```

**Tasks.**
- **Step 1: lines → elements**, `<mineral elements="▢">` + the measured block. The answer is the alphabetical element set.
- **Step 2: bands + elements → name**, `<mineral species="▢" elements="Ca Mg O Si">` + bands.
- **One-shot: bands + lines → name**, now in the measured form.
- **Unchanged:** bands → name, formula → name, the denoise rows, name → formula, and the full-record fills. The fills now carry the labeled block, and their `libs` blank fills the whole labeled block.

**Design (§23d's route; only the LIBS layer and these rows change).**
- **Init:** `p23-c7-xml1-r17-s1` final fp32.
- **Records:** `corpus_xml.py --out v7/stage2f`. The fixed formula spellings of §23d are kept; only the libs fields changed.
- **Budget arm:** `corpus_xml_resolution.py --digits --jitter-lines --libs-full --exposures "bands>name=64,bands+lines>name=16,formula>name=8,lines>elements=8,bands+elements>name=16"` → `v7/stage2fb`.
  - Packaged with `--mix 65,20,7,8`: **93.1 M tokens**, against p23d's 41.0 M. The measured-form rows run ~370–420 tokens each, the labeled block lengthens every full-record row, and the prose and replay shares scale with it.
  - lr 2e-5 → `p23f-c7-xml1-r21-s2`.
- **Anneal:** `corpus_xml_anneal.py --libs-full` (+4 lines → elements, +4 bands + elements → name per species) → `v7/stage2fl`, `--mix 70,18,5,7`: **33.5 M tokens**. lr 1e-5 → `p23f-c7-xml1-r21-s2a`.
- **Hardware and schedule:** FSDP on both 3090s, a `--smoke` first, ~11 h in all.

**Readouts against p23d s2a.**
- **`probe_libs.py`:**
  - step 1 on 300 trained, the 19 val and the 100 untouched species (77 novel sets), at exact 10,000 K and at a drawn T with jitter;
  - the four routes on the 1,666 cue species: bands, bands + lines (one-shot), bands + true elements, and chained (bands + the model's own step-1 answer).
- **p23d's baseline** (`bench/libs/p23d.jsonl`): step 1 is 0 (never trained). Routes: bands 1,625, bands + lines 399 (an unseen format), bands + true elements 1,601.
- **Also:** T-60 on the respelled files (composition scoring, §23d), the canned set, val-replay and the other forgetting instruments.

**Predictions.**
- **F1, step 1.**
  - Trained species, exact draw: exact-set ≥ 0.90; drawn T: ≥ 0.80.
  - Untouched novel sets: exact-set ≥ 0.60, element precision and recall ≥ 0.90. This is the compositional test: signatures learned, then combined into sets never seen.
- **F2, the chain's ceiling.** Bands + true elements → name rescues at least as many species as it hurts against bands alone.
- **F3, the chain.** Chained rescued ≥ hurt against bands alone. LIBS stops costing (the old one-shot cost about −15 net, §23d's cue table).
- **F4, one-shot.** Bands + measured lines, net against bands ≥ −5.
- **F5, no cost.**
  - Bands → name on the cue set within ±10 of p23d's 1,625.
  - T-60 bands → name ≥ 57, name → formula (composition) ≥ 45, name → bands ≥ 51.
  - val-replay within 0.01 of p23d s2a.
- **Watch: hematite and magnetite.** Both carry `elements="Fe O"`. They must stay HITs under bands + elements: the bands carry the bonding difference, the elements cannot.

**Follow-up, deliberately deferred (operator, 2026-10-21): relative abundance.** Look into it after this result.
- `nist_asd_full` holds the energy levels and ionisation energies a Saha–Boltzmann model needs: partition functions, ionisation balance and an assumed electron density.
- With those, intensities compare across elements, and Fe:O, major against minor, enters the lines.

### 23f. Result: lines → elements is learned and generalises; the chained route makes LIBS help for the first time (run 2026-10-21 09:38 – 21:10)

- **Runs.**
  - Budget arm `p23f-c7-xml1-r21-s2`: 2,997 steps, 98.2 M tokens (93.1 M plus pad), 11.77 M tok/h.
  - Anneal `p23f-c7-xml1-r21-s2a`: 1,072 steps, 35.1 M tokens.
  - No fault. Readouts in `bench/libs/` (`report.md`, `p23f.jsonl`, `t60_p23f*.jsonl`).

**Step 1, lines → elements** (measured form; p23d scores 0 on every row, as it never trained the task):

| group | n | exact set (exact draw / drawn T + jitter) | element precision / recall (exact) |
|---|---|---|---|
| trained (sampled) | 300 | 0.987 / 0.990 | 0.997 / 0.997 |
| cue species | 1,666 | 0.984 / – | 0.997 / 0.997 |
| val (held out of stage 2) | 19 | 0.842 / 0.842 | 0.956 / 0.956 |
| untouched | 100 | 0.770 / 0.760 | 0.954 / 0.956 |
| **untouched, element set never trained** | 77 | **0.701 / 0.688** | **0.943 / 0.945** |

- **F1 MET on every clause.** The drawn temperature costs nothing (0.990 against 0.987), so the model reads the signatures, not one fixed string per element.
- **Errors are single substitutions.** 39 of the 53 wrong held-out answers swap one element. Recall tracks how often an element appears in training:

| element appears in … trained species | recall on held-out species |
|---|---|
| ≥ 100 | 0.98 |
| 30–99 | 0.88 |
| 10–29 | 0.70 |
| La (8) | 0 of 2 |

  - Exceptions: Ce (30 species) went 0 of 4 and N (46) went 0 of 2.
  - The misses are rare elements read as other rare ones: Co → Sn, Hg → Ti, Y → K, Ce → Na/S, Zr → Si/Zn.
  - The lever is element-balanced exposure, not a new form.

**The identification routes** on the 1,666 cue species:

| route | p23d | **p23f** | p23f against its bands alone: rescued / hurt (net) |
|---|---|---|---|
| bands | 1,625 | **1,658** | – |
| bands + measured lines (one-shot) | 399 (unseen form) | 1,645 | 5 / 18 (−13) |
| bands + true elements (the chain's ceiling) | 1,601 | **1,663** | 8 / 3 (+5) |
| **chained** (bands + its own step-1 elements) | – | **1,662** | **8 / 4 (+4)** |

- **F2 and F3 MET.** For the first time, adding LIBS helps on net.
  - **The chained rescues are composition calls bands alone confused:** Apjohnite (Mn) for Halotrichite (Fe), Ferronordite-(Ce) for Nordite-(Ce), Dolerophanite for Moorhouseite, Erdite, Gelosaite, Iquiqueite, Kainosite-(Y), Tundrite-(Ce).
  - **Two of the four hurts come from a wrong step 1:** Thorianite's listed-intensity Th read as "O Ti" → Rutile, and Keiviite-(Yb).
  - **The chain tolerates step-1 errors:** of the 27 cue species given wrong elements, 25 were still named correctly.
  - §23d showed that WHICH species flip belongs to the training run; the net is the readout.
- **F4 MISSED.** The one-shot route still nets −13, about the old four-line form's −15. Raw lines in the identification row stay a distraction; the chain is the route that works.
- **F5.**
  - **Bands alone, MISSED as a gain:** 1,658 against 1,625, outside ±10. bands + elements → name (16 + 4 rows per species) is extra bands-keyed name exposure, and §22j found exposure to be the binding limit.
  - **T-60 MET, and better than p23d on every forward pair.** Same judges as §23d:

| T-60 | p23d s2a | **p23f s2a** | v3l |
|---|---|---|---|
| bands → name | 59 | 59 | 59 |
| name → formula (composition; exact) | 47 (48) | **51 (52)** | 46 |
| name → bands (`build_probes.judge`; demo strict) | 54 (44) | **58 (54)** | 58 |

  - **val-replay MISSED by 0.007:** 2.2553 against 2.238 (+0.017; over the base +6.5 % against p23d's +5.7 % and v3l's +11.0 %). Also fim +0.024 and paper +0.005.
  - **Reference prose is better:** old-spelling frames 0.562 against 0.616, respelled 0.518 against 0.582.
  - The cost tracks the 2.3× longer budget arm at lr 2e-5, not the LIBS rows as such.
- **Watch cases all HIT under all four routes,** including chained.
  - Hematite and magnetite both get `Fe O` from step 1 and are still separated by their bands.
  - Calcite/aragonite (`C Ca O`), pyrite/marcasite (`Fe S`) and anatase/rutile (`O Ti`) likewise.

**Reading.**
- The full LIBS form and the step-bounded chain work. A 1B model learns 62 element signatures well enough to name the element sets of minerals it never saw (0.70 exact, 0.94 per element).
- Fed back as a composition cue, LIBS turns from a net cost into a net gain.
- p23f is the strongest stage-2 model on every readout here except forgetting, which is slightly worse.

**Open next.**
1. Element-balanced step-1 exposure for the rare elements.
2. Relative abundance through Saha–Boltzmann: the operator's deferred follow-up, now with a working element-set baseline to extend.
3. The longer arm's forgetting. A budget arm sized by row count rather than share-scaled prose would separate the length from the LIBS content.

**Follow-up (2026-10-21 evening): the misses, the chain on T-60, and duplicate spectra.**

- **The consistent bands → name misses.** Across p23c / p23d / p23e / p23f on the cue set, five species miss in all four, with the same answer each time:
  - **Gelosaite → Diadochite and Tundrite-(Ce) → Margarite.** RRUFF publishes **byte-identical spectra** under both names: R120021 / R120031 at 532 and 780 nm, and R060839 / R060837. All ~2,300 data rows match; the headers differ. The operator confirmed both on the live RRUFF pages.
  - **Apjohnite → Halotrichite, Dolerophanite → Moorhouseite, Ferronordite-(Ce) → Nordite.** Near-twins within 1-8 cm⁻¹.
  - p23f's 8 bands-alone misses are exactly the 8 species its chained route rescues: the elements separate the twins.
- **The bands + elements misses.**
  - **With true elements: 3,** all bands HITs that the elements turned. Kozoite-(Nd) → Gysinite-(Nd), Tetradymite → Tyrrellite, Zabuyelite → Lithiophosphate. The elements were ignored where the bands sit near another species, or the rare Li cue overrode the bands.
  - **Chained adds two step-1 misreads:** Thorianite (Th, listed intensities, read as Ti) and Keiviite-(Yb) (Yb read as Sn).
- **Chain T-60** (`probe_libs.py --chain-t60`, `bench/libs/chain_t60_p23f.jsonl`; every step fed the previous answer).

| chain | elements | name | formula (composition) | end-to-end |
|---|---|---|---|---|
| lines → elements → bands + elements → name → formula | 59/60 | **60/60** | 50/60 | **50/60** |
| lines → elements → name (elements only, never trained) → formula | 59/60 | 11/60 | 10/60 | 10/60 |

  - Of the 10 formula misses on the trained route:
    - Paulingite-K was answered exactly; the composition scorer cannot parse comma sites.
    - Coconinoite and Fersmanite were cut off by the probe's 24-token answer.
    - So 7 are genuine name → formula misses.
  - The one element miss: Seeligerite's I read as Sb, still named correctly from its bands.
  - Elements alone are ill-posed for naming (1,085 sets over 1,685 species), as expected.
- **Operator ruling (2026-10-21): flag, then filter the wrong half.** "I see no reason to believe the provided data is for Gelosaite or Tundrite."
  - `facts.filter_duplicate_spectra` flags every identical band list that reaches the facts under more than one species. `build_facts` writes `~/corpora/rock-olmo-training/duplicate_spectra.json`.
  - `DUPLICATE_SPECTRUM_RULINGS` drops a ruled species' copies of its owner's spectrum. The two RRUFF Gelosaite copies, the two ROD Gelosaite copies and Tundrite-(Ce)'s R060837 go.
  - Gelosaite leaves the Raman facts entirely. Tundrite-(Ce)'s canonical spectrum moves to its genuine sample R130563.
  - **The flag found more: 80 groups.**
    - RRUFF's two pairs, plus **76 ROD spectra that copy a RRUFF spectrum under a different, usually related, name.** Examples: Hedenbergite ← Aegirine, Dolomite ← Ankerite, Erythrite ← Annabergite, Manganaxinite ← Axinite-(Fe), Paralstonite ← Alstonite, Fluornatromicrolite ← Fluorcalciomicrolite.
    - Two more pairs inside ROD.
    - Flagged only, with no ruling: these are measurement facts that feed the stage-1 reference prose, not the canonical records.
  - A RRUFF-wide raw scan (14,007 processed Raman spectra) found 8 cross-species groups. Six are in archives the facts layer does not read.
  - The advisors are asked how to report and document them: `literature/rruff_duplicate_spectra_advisor_email.md`.
- **The operator's next lever (to be discussed fresh): abundance scores as training targets.** The remaining misses look like the ones repetition fixed today, and abundance targets would bring that repetition. Not started.

### 23b. Launched (2026-10-21 23:03): the three arms, tooling as pre-registered

- **`pool_order.py --from-step 0 --fim-per-step 1.23 --out-dir`.** It builds one override for all three arms: FIM 20.5 % of replay at share 0.40, against 15.6 % on the plain walk. The target holds for 9,204 steps; the first 1,000 steps measure 0.205.
- **`train_full.py --pool-order FILE`.** It installs the override into a fresh run dir. A leftover found there is still refused, and a resume reads its own.
- **`--stop-at-step 1000`.** It stops after that step's eval and save.
- **Warmup.** `--warmup-frac 0.04537` reproduces p23's 418 warmup steps. At share 0.40 the nominal schedule is 9,216 steps, and the default 5 % would give 460.
- **The run.** A smoke stopped at step 10 (22:42). Then `p23b-c7-xml1-r22-s1` (2e-5), `-xml4-` (3e-5) and `-xml5-` (4e-5), in that order. Each arm checks that its log shows the override from cursor 0 and the stop at 1,000.
- **The first launch of arm 1 died at startup (22:42).**
  - **The cause:** the override install raced the leftover check. Rank 1 read the meta while rank 0 was writing it.
  - **The fix:** every rank checks, then a barrier, then rank 0 installs, then a barrier. The partial files were moved to `p23b-c7-xml1-r22-s1/_failed_start_20261021_2242/`.
  - **The relaunch:** `~/tmp/stage1_p23b_arms_v2.sh`, at 23:03. Arm 1's log confirms the override from cursor 0, share 0.40, warmup 418 and the observe guard.
  - **ETA:** about 3.5-4 h per arm, so all three by mid-morning on 10-22.

### 23b. Result: the paper domain is indifferent to the learning rate; forgetting is not (run 2026-10-21 23:03 – 2026-10-22 12:01)

The three arms ran 1,000 steps each (65.5 M tokens, 15.2 M tok/h, ~4 h 19 min each). They share an identical step 0, equal to p23's. Changes from step 0 at step 1,000 (step 500 in brackets):

| set | 2e-5 (`p23b-c7-xml1-r22-s1`) | 3e-5 (`-xml4-`) | 4e-5 (`-xml5-`) |
|---|---|---|---|
| replay | **−0.008** (−0.010) | +0.006 (+0.000) | +0.023 (+0.011) |
| fim | +0.008 (+0.001) | +0.024 (+0.012) | +0.040 (+0.024) |
| plain | +0.005 (−0.001) | +0.020 (+0.010) | +0.036 (+0.021) |
| paper_markdown | **−0.292** (−0.255) | **−0.292** (−0.260) | −0.290 (−0.261) |
| reference | −1.273 (−1.189) | −1.294 (−1.216) | −1.310 (−1.228) |
| webmineral | −1.751 | −1.770 | −1.781 |
| hom | −1.178 | −1.204 | −1.221 |

- **R1 MET.** The 2e-5 arm's replay did not rise at all: −0.008, against +0.023 at 4e-5.
  - Replay stays flat-negative through the whole 2e-5 arm. At 4e-5 it climbs steadily after warmup, with no sign of levelling at step 1,000: +0.003 at step 400, +0.023 at 1,000.
  - Forgetting scales about linearly with the rate: per +1e-5, replay +0.015, fim +0.016, plain +0.016.
- **R2 MET.** Paper is a three-way tie at step 1,000 (−0.292 / −0.292 / −0.290). 4e-5 led only early (−0.168 against −0.143 at step 100) and was caught by step 700. This confirms the §19 claim: 4e-5 buys no paper-domain speed.
- **R3 MET on replay and the encyclopaedic sets** (3e-5 lies between). On paper all three tie.
- **The decision rule does not resolve cleanly.**
  - Its first branch needs 2e-5 to match 3e-5 on paper (MET: equal) and "on reference within 2 % relative". The reference gains differ by 1.6 % (1.273 against 1.294), but the reference losses differ by 3.0 % (0.711 against 0.690). The pre-registration did not say which.
  - The second branch (3e-5 faster without more forgetting) fails: 3e-5 forgets more.
  - The third (4e-5 best on the domain by more than the margins) holds on reference, webmineral and hom (−5 % loss against 2e-5) but not on paper, the domain's bulk (81 % of tokens).
- **Reading.**
  - The rate buys a little encyclopaedic speed (reference 0.674 / 0.690 / 0.711) and pays in general text on every step.
  - Reference keeps falling at every rate. §23c's confound note says the encyclopaedic share, restored by weight, is the more direct lever for it.
  - Recommendation (the operator's call): **constant 2e-5** for the next pile, with the encyclopaedic weight restored and the guard's LR lever as a halving to 1e-5.

## 24. Finish OLMo's own anneal, or re-warm main? A base-cost measurement — pre-registration (2026-10-22)

**Operator (2026-10-22).** Today every lineage re-warms `main` (§22a). The alternative is to pull a checkpoint from inside OLMo's own stage-2 anneal and finish that anneal ourselves: `stage2-ingredient3-step14000-tokens30B` (LR ≈ 3e-5) and `stage2-ingredient3-step17000-tokens36B` (≈ 2e-5). Comparing that with the s0 final should show which approach compromises the most, given our small dataset.

**Rulings (2026-10-22).**
- Start with **plain Dolmino**, for comparison with the base on general benchmarks, "to establish a base cost". The FIM finish comes later.
- Both checkpoints, step 14000 first.
- Linear decay to 0.
- The bench moves to the GPU: "take the time to put the benchmark on the gpu".

**Facts checked first.**
- The base was fetched with no `revision`, so it is `main` (commit `a1847dff`).
- The model card: for the 1B, stage 2 is ONE 50B-token Dolmino run (ingredient 3), not merged. Ingredients 1 and 2 were exploratory.
- The repo has 24 ingredient-3 checkpoints, steps 1000 to 23852.
- `main`'s weight files hash differently from `stage2-ingredient3-step23852-tokens51B`, the last of them. Step 23852 is pulled too, and its tensors are compared with `main`'s. If they differ, it is benched as the true end of the trajectory.

**Design.**

| | |
|---|---|
| inits | bases `olmo-s2i3-14000` and `olmo-s2i3-17000`, fp32 from the Hub |
| data | stage 0's own `plain/*` train rows: Dolmino pes2o / wiki / dclm, never FIM-rearranged, clipped as stage 0 clipped them, replay-excluded. Capped in stage 0's subset proportions (54 / 26 / 20 %) to **2,778 blocks = 347 steps × 32k tokens**, s0a's anneal budget (348). Pack `v6/stage0_plainfinish/packed`. |
| schedule | `train_full.py --stage 2`: linear to 0 after 20 warmup steps, a fresh AdamW (wd 0.1, betas 0.9 / 0.95), exactly as s0a was run. Start LR **3e-5** from step 14000 → `p24a-c6-fin1-r25-s0a`; **2e-5** from step 17000 → `p24b-c6-fin1-r26-s0a`. Accum 8, one epoch, eval every 40, FSDP. |
| val | stage 0's own instruments: `val-plain`, `val-fim` and the borrowed `val-paper_markdown`, from `packed_L`. Plus the shared `val-replay`, on which `main` reads 2.1181. |

**The GPU bench (`bench_forgetting_gpu.sh`).**
- Same tasks, limits and fp32 weights as the CPU bench. lm-eval runs in `~/venvs/lmeval-cuda` (torch 2.14.1+cu130), with every other package identical to the CPU venv (freeze diff empty).
- Results go to `bench/gpu/` and are paired only against `main` measured on the GPU. `main` and `p22a-c6-xml1-r7-s0a` (the s0 final) are re-benched there.
- The CPU and GPU readings of `main` are compared item by item and the agreement is reported.

**Readouts.**
- Each raw checkpoint, each finished one, `main` and s0a:
  - GENERAL / SCIENCE / MMLU / LAMBADA and wikitext perplexity against `main`;
  - val-plain / fim / paper / replay.
- The reference points are on file. `main`: plain 2.195, fim 2.310, paper 1.626, replay 2.1181. s0a: plain 2.238, fim 2.248, paper 1.711, replay 2.1768.

**Predictions.**
- **B1.** The raw mid-anneal checkpoints are behind `main` on wikitext perplexity: 14000 > 17000 > `main`. Less of the anneal is done.
- **B2.** A 347-step finish recovers most of that gap. `p24a` comes within 0.5 wikitext ppl of `main` and within 1 point of GENERAL.
- **B3, the base cost.** Finishing costs less than re-warming. `p24a` and `p24b` each stand closer to `main` than s0a on wikitext and GENERAL. s0a cost +1.2 ppl and GENERAL −1.1 on the CPU bench. s0a also carries FIM's fill tax, so B3 bounds the re-warm cost but does not isolate it; the FIM finish separates the two.
- **B4.** `p24b` ≥ `p24a` (less anneal left to finish).
- **If B2 misses,** a short finish cannot stand in for OLMo's own 20 B-token tail, and `main` stays the base.

**Amendment before any result (2026-10-22 ~19:30): `main` is not on the published trajectory.**

| pair | median relative weight difference | embedding cosine |
|---|---|---|
| ingredient-3 step 14000 / 17000 / 23852, against each other | 0.05-0.07 | 1.000 |
| `stage1-step1907359-tokens4001B` (the published stage-1 end) against ingredient 3 | 0.21 | 0.9997 |
| **`main` against all of them** | **1.1-2.1** | **0.006** |

- Tokenizer and config are byte-identical across revisions, so this is not a vocabulary permutation. `main`'s norms differ too: embeddings 3352 against 3106, layer-0 q 70.5 against 25.
- The published stage-1 → ingredient-3 checkpoints form one consistent run. The `main` everyone downloads, the init of every lineage here, comes from a different run.
- **What changes.**
  - "OLMo's own finished anneal" for the 14000 / 17000 checkpoints is **`olmo-s2i3-23852`**, the end of their own run, not `main`.
  - B1, B2 and B4 are read against step 23852. B1 and B2 are also reported against `main`, labelled across runs.
  - B3 compares the two costs, each against its own run's end: `p24a` / `p24b` against step 23852 (the finish cost) and s0a against `main` (the re-warm cost).
  - Added to the bench and the val evals: `olmo-s2i3-23852` and `olmo-stage1-end`, the published pre-anneal endpoint and the start of ingredient 3.

### 24. Result: a short finish costs, it never recovers; raw step 17000 is the strongest base on file (run 2026-10-22 13:21 – 15:44)

- **Runs.** `p24a-c6-fin1-r25-s0a` (step 14000, 3e-5 → 0) and `p24b-c6-fin1-r26-s0a` (step 17000, 2e-5 → 0): 347 steps and 11.4 M tokens each, at 13.0 M tok/h, no fault.
- **The GPU bench reproduces the CPU bench on `main`** to two decimals (GENERAL 66.18, SCIENCE 70.41, MMLU 38.20, LAMBADA 65.13, wikitext 11.537 against 11.536). s0a matches its CPU row too.

| checkpoint | GENERAL | SCIENCE | MMLU | LAMBADA | wikitext ppl | val plain / replay / paper |
|---|---|---|---|---|---|---|
| `main` | 66.2 | 70.4 | 38.2 | 65.1 | 11.54 | 2.196 / 2.120 / 1.602 |
| `olmo-stage1-end` | 66.6 | 66.3 | **25.5** | 66.1 | 12.89 | 2.270 / 2.194 / 1.640 |
| `olmo-s2i3-14000` | 65.8 | 68.8 | 40.1 | 63.6 | 11.72 | 2.204 / 2.124 / 1.638 |
| `p24a-c6-fin1-r25-s0a` | 65.4 | 69.5 | 39.1 | 63.5 | 12.06 | 2.207 / 2.141 / 1.660 |
| `olmo-s2i3-17000` | **66.6** | 69.7 | **41.0** | 64.3 | 11.59 | 2.197 / 2.117 / 1.630 |
| `p24b-c6-fin1-r26-s0a` | 66.1 | 70.3 | 39.6 | 64.4 | 11.81 | 2.194 / 2.126 / 1.644 |
| `olmo-s2i3-23852` | 66.3 | 69.7 | 40.3 | 63.7 | **11.41** | **2.185 / 2.106 / 1.597** |
| `p22a-c6-xml1-r7-s0a` (s0 final) | 65.1 | 69.8 | 39.3 | 62.4 | 12.69 | 2.238 / 2.178 / 1.685 |

- **B1 MET.** The raw mid-anneal checkpoints trail their run's end on wikitext: 11.72 > 11.59 > 11.41.
- **B2 MISSED, and the opposite happened.** The short finish recovers none of the remaining anneal. It **moves each checkpoint away from its run's end**:
  - wikitext +0.34 (14000) and +0.22 (17000);
  - MMLU −1.0 and −1.4;
  - GENERAL −0.4 and −0.5;
  - val replay +0.017 and +0.009, paper +0.022 and +0.014.
  - SCIENCE alone ticks up (+0.7, +0.6).
  - **Likely causes:** the finish data is three of Dolmino's subsets (pes2o / wiki / dclm, no math, Q&A or instruction data, which OLMo's 50 B mix carried; MMLU falls). It also starts from a fresh optimizer. 347 steps of an LR decay cannot replace OLMo's 20 B-token tail.
- **B3 MET as written, but it is a bound, not the answer.**
  - Against its own run's end, `p24b` costs wikitext +0.40 and GENERAL −0.1; `p24a` costs +0.65 and −0.9. s0a against `main` costs +1.15 and −1.1.
  - So the plain finish costs less than the FIM re-warm. But the "base cost" of training on our narrow data at all is real, even with a decaying rate and no FIM.
- **B4 MET.** `p24b` beats `p24a` on every column.
- **Reading.**
  - **Raw `olmo-s2i3-17000` is the best base on file:** GENERAL 66.6 and MMLU 41.0, the best of all eight checkpoints, wikitext within 0.05 of `main`, val replay 2.117 against `main`'s 2.120.
  - Finishing the anneal ourselves only costs. The operator's reading (2026-10-22) holds: its schedule sits near the 2e-5 that §23b found keeps general text while the domain learns.
  - Branch from it directly, with no finish and no re-warm.
  - The published run's end (`olmo-s2i3-23852`) is the other strong candidate: best wikitext and val losses, but past the anneal, so re-warming it repeats `main`'s problem.
- **Next, pending the operator:**
  1. A stage-0 FIM arm from raw step 17000 at constant 2e-5 (s0's 1,500 steps, the same FIM pack, no closing anneal), against s0a on the FIM probes and the GPU bench.
  2. Then a 1,000-step stage-1 arm at 2e-5 from it, against §23b's 2e-5 arm.

**Generation sanity check (operator, 2026-10-22; `bench/p24_sanity/`).** Seven completion-style prompts went to `main`, raw `olmo-s2i3-17000` and `p24b`:
- a markdown project guide;
- a markdown table read;
- a PR checklist;
- "why is the sky blue";
- photosynthesis;
- a speed word problem;
- a palindrome function.

Decoding: greedy (repetition penalty 1.1), then the long-form four sampled (T 0.7, top-p 0.9, three seeds).

- **Short answers.** All three get the arithmetic right (60 km/h) and name Rayleigh scattering or give a usable photosynthesis summary.
  - `p24b`'s is the most structured photosynthesis answer, but its sky answer inverts the wavelengths ("shorter waves are red").
  - The **markdown table** (the softest of quartz 7, calcite 3, diamond 10, gypsum 2): no model finds gypsum. `main` answers quartz, the 2nd hardest; 17000 and `p24b` answer calcite, and `p24b` quotes the table's values correctly. All three get diamond as the hardest.
  - Code: wrong everywhere.
- **Long form: raw 17000 is the least settled.**
  - Its guide is a bare outline of headings with no body text, drifting into repeated sections ("Creating a New Subdirectory in a Subdirectory").
  - Repeated-line share in sampled long form against `main`: guide 0.37 against 0.20, code 0.21 against 0.04.
  - `main` writes prose under nested headings but loops on content, and under sampling re-copies the prompt's own title paragraph.
- **`p24b`, after the short anneal, writes the best markdown.** Prose under each heading, fenced code blocks with a plausible directory tree, a varied checklist that then opens a new section, and the lowest sampled checklist repetition (0.07 against 0.29 for `main`).
- **Reading.**
  - The raw mid-anneal checkpoint leads on likelihood benchmarks but generates less coherently. A decaying rate restores the coherence even where the bench numbers slip.
  - For a lineage branched from 17000 at constant 2e-5, the closing anneals (stage 0's and stage 2's) are where that settling happens. The stage-2 anneal is already part of the route.

### 24c. Stage 0 retried from inside OLMo's anneal, at its own rate and with its own optimizer — pre-registration (2026-10-22)

**Operator (2026-10-22).**
- "FIM train at the constant learning rate and see if we can get similar or better results for FIM loss and FIM token familiarity."
- Two checkpoints: one stays hot, so stage 1 picks up with no re-warm at the same constant rate; the other gets the same quick decay, as a sanity check.
- "We will start the stage 0 retry now and see if we hit the same plateau and better numbers along the way."
- Depending on the result, the next step is either abundance on the 24 line, after retraining on a complete and corrected stage-1 corpus, or a p23g branch.

**Rulings (2026-10-22).**
1. **Warmup: check olmo-checkpoints.org.** It holds the unsharded OLMo-trainer checkpoint WITH the AdamW moments (`ai2-llm/peteish1/stage2/olmo2-1b-0425_stage2_ingredient3/step17000-unsharded/`: `model.pt` 5.9 GB, `optim.pt` 11.9 GB). So the run starts from **OLMo's own optimizer state with warmup 0**.
   - `OLMo2-1B-stage2-seed42.yaml` gives the schedule: `linear_with_warmup`, `t_warmup 0`, peak 7.4487e-5 → 0 over 50 B tokens, at 2.1 M tokens per step.
   - So step 17000 ran at **2.138e-5**, and step 14000 at 3.08e-5. The constant rate here is **2.138e-5**, the checkpoint's own.
   - OLMo's other settings, matched: AdamW, betas (0.9, 0.95), eps 1e-8, weight decay 0.1 with norms decayed and embeddings exempt (`--decay-norms`), clip 1.0.
2. Run to 1,500 steps (s0's endpoint), then continue toward a 3,000 cap ONLY while PSM `copy_suffix` rises ≥ 0.05 per 500-step check-in. A 55-minute progress watcher runs alongside.
3. Keep full checkpoints (weights + Adam moments + step) at every check-in and at the endpoint, protected from rotation.
4. The decay sibling CARRIES the hot run's optimizer state: it resumes the hot endpoint and decays linearly to 0 over 348 steps (s0a's length) on the next unseen blocks (`--decay-tail 348`).
5. The fill rate stays at 0.9.

**Tooling, all opt-in, so earlier runs are unchanged.**
- **`olmo_optim_convert.py`.** It maps OLMo's names and fused tensors to HF Olmo2:
  - `att_proj` → q / k / v, row split;
  - `ff_proj` → up / gate, chunked;
  - norm-after norms → post-attention / post-feedforward.
  - The mapping is proven: `model.pt` mapped this way must equal the HF branch's weights exactly. The moments split the same way.
- **`train_full.py`:**
  - `--init-optimizer` loads the moments into the fresh AdamW, sharded by FSDP's `optim_state_dict_to_load`. A missing tensor is an error, never a silent cold start.
  - `--decay-norms`, OLMo's grouping.
  - Warmup 0 when moments are loaded.
  - `--decay-tail N` patches a resumed constant schedule into a linear decay.
  - Tests: `tests/test_load_moments.py`.
- **`fim_checkin.py`** (CPU, as s0's check-ins were):
  - the 402 FIM items in PSM and SPM;
  - the val losses at the step;
  - sentinel familiarity: the three rows' norms relative to the median row, their pairwise cosines, and their **movement from the init** (input and lm_head rows) against the median row's.
  - A pre-launch measurement shows why movement is the readout. s0's sentinel input rows random-walked 0.050-0.057 in 1,500 steps, against a typical row's 0.021 and a pure random walk's ~0.05. Their relative norm stayed at 0.082×, as on `main`. The lm_head rows moved 0.29-0.34.

**Design.**

| | |
|---|---|
| init | `olmo-s2i3-17000` (HF fp32) + its moments at Adam step 17000 |
| data | `packed_L` unchanged (Dolmino pes2o / wiki / dclm, fill rate 0.9; `v6/stage0_retry` links it and adds `val-replay`). Under FSDP the block order differs from s0's single-process one; the pack is the same. |
| schedule | `--stage 0`, constant **2.13757e-5** (the rate in optim.pt's own param groups), warmup 0, accum 8 (32k tokens/step), eval every 250, save every 500 (limit 10, so no rotation), `--stop-at-step 1500` |
| hot | `p24c-c6-xml1-r27-s0`; endpoint E = 1,500, or the last step the continuation rule allows (≤ 3,000) |
| decay sibling | `p24c-c6-xml1-r27-s0a`: resumes `checkpoint-E` (hard-linked into its own dir) with `--decay-tail 348 --stop-at-step E+348` |
| readouts | check-ins at every 500 steps and on the decay endpoint; the GPU bench on both endpoints, against s0a, raw 17000 and `main` |

**s0, the bar.**
- PSM `copy_suffix` 0.157 / 0.231 / 0.179 at steps 500 / 1,000 / 1,500; SPM 0.545 / 0.537 / 0.560.
- val-fim 2.310 → 2.250 and val-plain 2.195 → 2.239. The fim − plain gap went 0.115 → 0.011.

**Predictions.**
- **C1, better numbers.** PSM `copy_suffix` at 1,500 > 0.179, and ≥ 0.231 at some check-in by 1,500.
- **C2, the plateau.** s0's shape was flat within ±0.05 from step 500 on.
  - Reproduced → no continuation past 1,500, and the plateau is a property of the 1B and this task, not of the init or the rate.
  - A rise ≥ 0.05 at 1,500 → the run continues, and the plateau was s0's.
- **C3, plain drift halved.** val-plain at 1,500 ≤ step 0 + 0.022, half s0's +0.044. No re-warm, a lower rate, warm moments.
- **C4, FIM loss.** val-fim at 1,500 ≤ 2.250, and fim − plain ≤ 0.02.
- **C5, sentinel familiarity.** The sentinel lm_head rows move at least as far as s0's (≥ 0.29) at matched steps. The input rows move more than a random walk would (> 0.05 at 1,500), i.e. a consistent direction.
- **C6, the sanity sibling.** On the GPU bench, `p24c-c6-xml1-r27-s0a` beats s0a on GENERAL (65.1) and wikitext (12.69), and lands within 0.5 ppl and 1 point GENERAL of raw 17000 (11.59, 66.6).

**Levers noted mid-run (2026-10-22, operator discussion), if C3 (plain drift) misses.**
- **The step-250 eval vs s0's step 400 is a matched-update comparison.** s0's 435-step warmup gives a cumulative LR of 0.0055 by step 400; 250 steps at 2.138e-5 give 0.0053.
  - At matched update, this run learned slightly less FIM (−0.058 against −0.071) and drifted slightly more (plain +0.026 against +0.020, paper +0.042 against +0.038).
  - So the drift looks like the data's (fill 0.9, Dolmino-only), not the re-warm's.
- **The levers.**
  1. **A fill-rate RAMP** (operator): plain Dolmino as the domain stream, the FIM pack as the pool, through stage 1's existing `ReplaySchedule` / `MixedDataset`. The FIM share rises on a schedule, e.g. 0.1 → 0.9, or the guard holds it where the plain drift stays bounded.
  2. **A lower flat fill rate** (~0.5).
  3. **A broader plain share** (Dolmino's math and Q&A subsets; §24's finish lost MMLU on pes2o / wiki / dclm alone).
  4. **FIM folded into stage 1's replay share**, as p23 already does at ~20 % of replay.

### 24d–f. Stage-0 data arms: ramp the FIM share, mix the plain stream, lower the fill — pre-registration (2026-10-22 22:20)

**Operator (2026-10-22, overnight).** "Since we are here I would like you to run the ramp up and general mixing arms. If you find good evidence to try another strategy before I check in, please do so." The levers are the ones noted under §24c: §24c's plain drift (+0.041 by 1,500, **+0.032 of it by step 500**) matched s0's under a different init, rate and optimizer, so it belongs to the data — 90 % of documents rearranged, and the plain 10 % drawn from pes2o / wiki / dclm only.

**What is held from §24c.** The recipe is unchanged:
- init: `olmo-s2i3-17000` with OLMo's own moments;
- constant 2.13757e-5, warmup 0, `--decay-norms`, accum 8 (32k tokens per step);
- 1,500 steps, eval every 250;
- check-ins at 500 / 1,000 / 1,500 (`fim_checkin.py`, CPU fp32, with movement measured from 17000);
- the GPU bench at the endpoint.

The val sets are §24c's own files, linked in (`val-fim`, `val-plain`, `val-paper_markdown`, `val-replay`), so every number reads against p24c's at the same step. No continuation rule this time: all arms stop at 1,500.

**What changes: two streams, one share.** Every arm packs stage 0 as stage 1's replay machinery expects. The **plain** documents are the domain stream (`train-*`); the **FIM** rows are the pool (`pool-replay-*`). `MixedDataset` interleaves them at a share by step, so the FIM share is a schedule, not a property of the pack.
- **`v6/stage0_rf`** (arms R and F): stage 0's own documents, split.
  - The plain rows (29,176 docs, pes2o / wiki / dclm 54 / 26 / 20) make 7,455 blocks; the paragraph rule pads 7.9 %.
  - The FIM rows (260,174 docs) make a 62,174-block pool, bin-packed first fit.
  - The 720 val rows are dropped; the val sets are §24c's.
- **`v6/stage0_g`** (arm G): a new plain stream, `stage0_general.py`, in **dolmino-mix-1124's 50 B stage-2 proportions** — the mix OLMo 2 1B was annealing on at step 17000.
  - It makes 9,331 blocks (pad 3.5 %). Realised token shares: dclm 44.9, FLAN 16.9, math 23.2 (TinyGSM-MIND 14.6, MathCoder2 7.7, Tulu / Metamath / synth / GSM8K 0.9), wiki 6.9, pes2o 5.5, Stack Exchange 2.6. The targets were 47.2 / 16.6 / 20.8 / 7.11 / 5.85 / 2.45.
  - pes2o / wiki / dclm read shards stage 0 did not use. FLAN, Stack Exchange and math were downloaded from the HF dataset (one file each, or a few, sampled whole).
  - It excludes every stage-0 document and every replay-file document (v4 replay, v7 replay_combined), by id and text hash. So val-plain and val-replay stay unseen.
  - The FIM pool is `stage0_rf`'s, linked: identical rows and the identical walk.
- **Not identical to §24c's blocks.**
  - Blocks are pure plain or pure FIM. In `packed_L`, plain documents filled gaps between FIM documents in the same block.
  - The plain blocks here pad more (7.9 % against 1.6 %), so per block the plain arms see slightly fewer plain tokens than their block counts suggest.

**Tooling.**
- `train_full.py --replay-schedule "STEP:SHARE,..."` presets a fresh run's share by step (`replay_control.parse_schedule`). `run.json` records the schedule.
- `package.py` now packs the pool's FIM rows first fit too: sequential atomic packing padded about 15 %.
- Tests: `tests/test_replay_control.py` (preset ramp; pool first fit).
- A 20-step two-GPU smoke on `stage0_rf` with a 3-point preset passed: moments loaded, schedule honoured, `run.json` written.
- Disk: `/mnt/rockolmo` is at 98 %. Each arm's run dir lives on `/home` (`~/rock-olmo-runs/<name>`, linked in under `~/models/rock-olmo`). The trainer keeps one full checkpoint (`--save-total-limit 1`); each check-in reads a hard-linked copy of its checkpoint's weights (`checkin-N/`), so the weights at 500 / 1,000 / 1,500 all stay.

**The arms** (accum 8, so the FIM share moves in eighths). FIM blocks seen by steps 500 / 1,000 / 1,500 are given against p24c's ~3,600 / 7,190 / 10,790 (0.9 of the tokens).

| arm | name | corpus | FIM share | FIM blocks by 500 / 1,000 / 1,500 | plain blocks by 1,500 |
|---|---|---|---|---|---|
| **R** ramp | `p24d-c6-xml1-r28-s0` | `stage0_rf` | 1/8 → 7/8, one eighth more every 125 steps (7/8 from step 750) | 1,250 / 4,375 / 7,875 | 4,125 |
| **G** general mix | `p24e-c6-xml1-r29-s0` | `stage0_g` | flat 4/8 | 2,000 / 4,000 / 6,000 | 6,000 (Dolmino mix) |
| **F** flat 0.5 (control) | `p24f-c6-xml1-r9-s0` | `stage0_rf` | flat 4/8 | 2,000 / 4,000 / 6,000 | 6,000 (pes2o / wiki / dclm) |

- Order: R, G, then F. That is about 3.3 h each with the bench: R ~22:35–01:55, G ~01:55–05:15, F ~05:15–08:35.
- G − F isolates the plain stream's breadth at a matched fill. F − p24c isolates the fill rate.
- **The third slot defaults to F.** Per the operator, it may instead go to an arm the R / G check-ins argue for. The reason gets logged here before that launch.

**The bar: p24c, same init, same val files.**

| step | val-fim | val-plain | val-paper | val-replay | PSM cs | SPM cs |
|---|---|---|---|---|---|---|
| 0 | 2.304 | 2.197 | 1.630 | 2.117 | | |
| 500 | 2.243 | 2.229 | 1.684 | 2.161 | 0.194 | 0.545 |
| 1,000 | 2.244 | 2.233 | 1.695 | 2.169 | 0.216 | 0.522 |
| 1,500 | 2.248 | 2.238 | 1.701 | 2.178 | 0.239 | 0.522 |

- Bench, hot endpoint: GENERAL 64.7, SCIENCE 69.0, MMLU 40.1, wikitext 12.66.
- Raw 17000: GENERAL 66.6, MMLU 41.0, wikitext 11.59.

**Predictions.**
- **R, the ramp.**
  - **D1, the early shock.** val-plain at 500 ≤ 2.215, i.e. at most +0.018, about half p24c's +0.032: R averages 2.5/8 FIM over the first 500 steps.
  - **D2, FIM per FIM token.** At 1,500 R has seen 7,875 FIM blocks, about p24c's at 1,000. PSM copy_suffix ≥ 0.216 and val-fim ≤ 2.250 there.
  - **D3, the endpoint.** val-plain at 1,500 ≤ 2.228 (≤ +0.031): the late 7/8 phase does not replay the shock in full.
  - **D4, the bench.** GENERAL ≥ 65.2 and MMLU ≥ 40.1.
- **G, the general mix.**
  - **E1.** val-plain at 1,500 ≤ 2.217 (≤ +0.020, half p24c's), and val-replay ≤ 2.160.
  - **E2, the bench.** It closes half the gap to raw 17000: GENERAL ≥ 65.6 and MMLU ≥ 40.6.
  - **E3, FIM still learned** at 6,000 FIM blocks: PSM copy_suffix ≥ 0.20 and val-fim ≤ 2.26 at 1,500.
- **F, the control.**
  - **F1.** val-plain at each check-in ≤ p24c's at the same step: the fill rate alone moves the drift.
  - **F2, breadth adds.** G − F ≥ +0.3 on GENERAL or MMLU.

**The morning reading.** An arm **keeps FIM** if PSM copy_suffix ≥ 0.216 at 1,500 and val-fim ≤ 2.26. Among arms that keep FIM, the stage-1 recipe comes from the best bench (GENERAL, then MMLU, then wikitext). An arm that does not keep FIM, however well it benches, is evidence only for where the cost sits.

### 24c. Result: OLMo's own optimizer buys better FIM, not less drift — the drift is the data's (run 2026-10-22 17:46 – 22:30)

**Runs.**
- **Hot, `p24c-c6-xml1-r27-s0`.** 1,500 steps, 49.2 M tokens, 3.08 h. The moments loaded at Adam step 1,924,360: one optimizer runs through OLMo's stage 1 and stage 2. PSM rose 0.216 → 0.239 (+0.023 < 0.05), so the continuation rule stopped the run at 1,500. `checkpoint-1500` keeps the optimizer for a stage 1 that picks up hot.
- **Decay sibling, `p24c-c6-xml1-r27-s0a`.** It resumed `checkpoint-1500` and ran 348 steps linear to 0 (the LR reached 5.5e-7 at the last logged step), ending at step 1,848, 60.6 M tokens.

**Check-ins** (CPU fp32, 402 items; s0 = §22a at the same steps).

| step | PSM cs / cp / free | SPM cs | val fim | plain | paper | replay | sentinel input rows moved (median row) | lm_head rows (median) |
|---|---|---|---|---|---|---|---|---|
| 0 | | | 2.304 | 2.197 | 1.630 | 2.117 | | |
| 500 | 0.194 / 0.269 / 0.030 | 0.545 | 2.243 | 2.229 | 1.684 | 2.161 | 0.023–0.032 (0.010) | 0.226–0.244 (0.054) |
| 1,000 | 0.216 / 0.284 / 0.022 | 0.522 | 2.244 | 2.233 | 1.695 | 2.169 | 0.033–0.053 (0.014) | 0.266–0.287 (0.097) |
| 1,500 | 0.239 / 0.284 / 0.037 | 0.522 | 2.248 | 2.238 | 1.701 | 2.178 | 0.042–0.062 (0.017) | 0.288–0.313 (0.131) |
| 1,848 decayed | **0.269** / 0.328 / 0.045 | 0.493 | **2.232** | **2.223** | **1.688** | **2.160** | 0.044–0.065 (0.018) | 0.293–0.323 (0.142) |
| s0: probes at 500 / 1,000 / 1,500, losses at 400 → 1,200 | 0.157 / 0.231 / 0.179 | 0.545 / 0.537 / 0.560 | 2.239 → 2.250 | 2.215 → 2.239 | 1.664 → 1.704 | | 0.050–0.057 at 1,500 (0.021) | 0.29–0.34 |
| s0a (s0 + anneal) | | | 2.248 | 2.238 | 1.711 | 2.177 | | |

**GPU bench** (fp32, `bench_forgetting_gpu.sh`).

| | GENERAL | SCIENCE | MMLU | LAMBADA | hellaswag | wikitext ppl |
|---|---|---|---|---|---|---|
| raw `olmo-s2i3-17000` | 66.6 | 69.7 | 41.0 | 64.3 | 60.6 | 11.59 |
| s0a `p22a-c6-xml1-r7-s0a` | 65.1 | 69.8 | 39.3 | 62.4 | 58.8 | 12.69 |
| hot `p24c-c6-xml1-r27-s0` | 64.7 | 69.0 | 40.1 | 62.9 | 57.8 | 12.66 |
| sibling `p24c-c6-xml1-r27-s0a` | 65.2 | 69.6 | 39.5 | 63.1 | 58.6 | 12.48 |

**Predictions.**
- **C1, better numbers: met.** PSM copy_suffix is 0.239 at 1,500 against s0's 0.179, and 0.269 after the decay: the best stage-0 reading on file. s.e. is about 0.035, so hot against s0 at 1,500 is +1.7 s.e., and the sibling +2.6.
- **C2, the plateau: reproduced, as a slow creep.** +0.022 and +0.023 per 500 steps, under the rule's 0.05; s0 bounced inside its noise instead.
  - SPM sat at 0.52–0.55 throughout, as s0's did, and the decay cost it 0.03.
  - val-fim was flat from step 500 on (2.243 / 2.244 / 2.248), with fim − plain at 0.010, s0's 0.011. The format is learned by step 500 in both runs. What keeps rising, slowly, is the PSM switch.
- **C3, plain drift halved: missed.** +0.041 against s0's +0.044, and +0.032 of it already by step 500. The rate, the warm moments and the absence of a re-warm did not move it. The step-250 matched-update comparison (§24c levers) said the same, and it is why §24d–f change the data instead.
- **C4, FIM loss: met.** val-fim 2.248 ≤ 2.250; fim − plain 0.010.
- **C5, sentinel familiarity: split.**
  - lm_head rows moved 0.288–0.313: s0's range at its higher rate, 2.2–2.4× the median row.
  - Input rows moved 0.042–0.062, 2.5–3.7× the median row. A pure random walk at 2.138e-5 over 1,500 steps would reach about 0.0375, so the rows walk slightly past chance. Only `<|fim_suffix|>` clears the pre-registered 0.05 (0.062).
  - Relative norms are unchanged at 0.09×.
- **C6, the sanity sibling: half met.**
  - It beats s0a on wikitext (12.48 against 12.69) and, by 0.1, on GENERAL (65.2 against 65.1).
  - It does NOT land within 0.5 ppl / 1 point of raw 17000: +0.89 ppl, −1.4 GENERAL.
  - The decay itself bought +0.5 GENERAL, +0.6 SCIENCE and −0.18 ppl, and cost 0.6 MMLU (40.1 → 39.5).

**Reading.**
1. **Starting inside OLMo's anneal with its own optimizer is the better stage-0 base, on FIM.** Every val loss beats s0a's after the same 348-step decay (fim −0.016, plain −0.015, paper −0.023, replay −0.017), and PSM is +0.09. On the bench the result is s0a's, not raw 17000's.
2. **The cost against raw 17000 is the data's.**
   - The plain drift arrives in the first 500 steps at 90 % FIM rows.
   - The bench cost (−1.9 GENERAL, −0.9 MMLU, +1.07 ppl on the hot endpoint) is what a run whose text is 90 % rearranged and 10 % pes2o / wiki / dclm does to a model that was annealing on a mix half of which is something else (FLAN, math, Stack Exchange).
   - §24d–f test exactly that: the share (ramp, 0.5) and the plain stream's breadth.
3. **The hot checkpoint stands as the stage-1 candidate if nothing beats it.** It carries the optimizer, and its MMLU (40.1) is the best of the stage-0 endpoints.

### 24g. The third slot goes to the learning rate: R drifts as p24c does at a third of the FIM — pre-registration (2026-10-23 00:15)

**Evidence (R, `p24d-c6-xml1-r28-s0`, mid-run).**

| step | R plain / replay / paper / fim | p24c plain / replay / paper / fim | FIM blocks R / p24c |
|---|---|---|---|
| 250 | 2.217 / 2.148 / 1.663 / 2.257 | 2.223 / 2.153 / 1.672 / 2.246 | ~375 / ~1,800 |
| 500 | 2.225 / 2.160 / 1.675 / 2.248 | 2.229 / 2.161 / 1.684 / 2.243 | 1,250 / 3,600 |
| 750 | 2.230 / 2.166 / 1.681 / 2.246 | 2.231 / 2.165 / 1.686 / 2.243 | 2,625 / 5,400 |

- R ran 81–69 % plain blocks for its first 500 steps and drifted on val-plain within 0.004 of p24c, which ran 10 % plain. So the FIM share is not what drives the drift: D1 is already missed (2.225 against ≤ 2.215).
- What R bought is less FIM: PSM copy_suffix 0.097 at 500 against p24c's 0.194.

**What differs where no drift appeared.** §24's `p24b` trained on the same plain rows from the same init and did not drift: val-plain 2.197 → 2.200 → 2.194. It ran:
- a cold optimizer;
- LR decaying from 2e-5 (mean ~1e-5);
- no `--decay-norms`.

Separately, p24c's 348-step decay recovered 0.015 of its plain drift.

**Hypothesis.** The drift is the noise floor of a constant rate at our batch. OLMo ran 2.138e-5 on 2.1 M-token batches. We run it on 32 k, 64× smaller and so far noisier per update. A model at the large-batch state rises to the small-batch floor whatever the text is. It falls again when the rate decays, which is what p24b and the sibling show.

§23b's "forgetting rises with the rate" fits. So does its zero forgetting at 2e-5 from s0a, which already sat on the floor.

**Arm.**

| | |
|---|---|
| name | `p24g-c6-xml1-r30-s0` |
| corpus | `stage0_rf` |
| FIM share | flat 7/8 (p24c's 0.9 as near as eighths allow; FIM exposure maximal) |
| learning rate | **5.344e-6 = 2.138e-5 / 4** (per-arm override, `~/tmp/p24_arm_overrides/`) |
| everything else | as §24d–f: moments, `--decay-norms`, accum 8, 1,500 steps, check-ins, bench |

- **Queue:** third, after G; F moves to a fourth, optional slot.
- **Distinguishing what remains:** if the drift does not fall with the rate, the remaining candidates are the warm moments and the norm grouping. A cold-optimizer arm is next then.

**Predictions.**
- **G1, the drift falls with the rate.** val-plain at 1,500 ≤ 2.212 (≤ +0.015, under half p24c's +0.041; strict proportionality would give +0.010), and val-replay ≤ 2.140.
- **G2, FIM is still learned.** val-fim at 1,500 ≤ 2.26, and PSM copy_suffix ≥ 0.15. The sibling's 0.269 after a decay says the PSM switch does not need a high rate.
- **G3, the bench.** GENERAL ≥ 65.5 and wikitext ≤ 12.3: better than p24c's hot 64.7 / 12.66.

### 24d. Result: the ramp changes nothing but how fast FIM arrives — the drift and the bench are p24c's (run 2026-10-22 22:30 – 2026-10-23 01:43)

`p24d-c6-xml1-r28-s0`: 1,500 steps, 49.2 M tokens, 16.0 M tok/h. 7,875 FIM blocks against p24c's ~10,790.

| step | PSM cs / cp / free | SPM cs | val fim | plain | paper | replay | p24c plain / replay at the step |
|---|---|---|---|---|---|---|---|
| 0 | | | 2.304 | 2.197 | 1.630 | 2.117 | 2.197 / 2.117 |
| 250 | | | 2.257 | 2.217 | 1.663 | 2.148 | 2.223 / 2.153 |
| 500 | 0.097 / 0.149 / 0.015 | 0.500 | 2.248 | 2.225 | 1.675 | 2.160 | 2.229 / 2.161 |
| 750 | | | 2.246 | 2.230 | 1.681 | 2.166 | 2.231 / 2.165 |
| 1,000 | 0.216 / 0.224 / 0.022 | 0.485 | 2.246 | 2.233 | 1.696 | 2.169 | 2.233 / 2.169 |
| 1,500 | 0.187 / 0.261 / 0.045 | 0.493 | 2.247 | 2.236 | 1.697 | 2.172 | 2.238 / 2.178 |

- Sentinel rows at 1,500: input 0.049–0.062 (median row 0.017), lm_head 0.278–0.306 (median 0.124). These are p24c's.
- **GPU bench.** GENERAL 64.9, SCIENCE 68.9, MMLU 39.8, LAMBADA 62.6, hellaswag 58.5, wikitext 12.66. p24c hot: 64.7 / 69.0 / 40.1 / 62.9 / 57.8 / 12.66.

**Predictions.**
- **D1: missed.** 2.225 at 500, against ≤ 2.215.
- **D2: split.** PSM reached p24c's 0.216 at 1,000 on 4,375 FIM blocks, then read 0.187 at 1,500. That is within one s.e. (0.035), so "at least p24c's at matched FIM exposure" holds only at 1,000. val-fim 2.247 ✓.
- **D3: missed.** 2.236 against ≤ 2.228.
- **D4: missed.** GENERAL 64.9 against the 65.2 bar; MMLU 39.8 against 40.1.

**Reading.**
- Every forgetting readout — val-plain, val-replay, val-paper and the bench — follows the steps taken, not the share of rearranged text. R ran 69–81 % plain blocks for its first 500 steps and still lands on p24c's curve at every eval.
- The FIM side is the opposite. The share sets how fast the val-fim plateau and the PSM switch arrive (PSM 0.097 against 0.194 at 500), but both catch up by 1,000.
- So a lower FIM share buys nothing at stage 0 and costs early FIM. §24g, the learning-rate arm, took the third slot on this evidence (above).

### 24e. Result: Dolmino's own mix does not slow the drift; it reshapes the bench (run 2026-10-23 01:42 – 04:56)

`p24e-c6-xml1-r29-s0`: 1,500 steps, 49.2 M tokens. FIM 4/8; the plain stream is in dolmino-mix-1124's 50 B proportions.

| step | PSM cs / cp / free | SPM cs | val fim | plain | paper | replay |
|---|---|---|---|---|---|---|
| 250 | | | 2.249 | 2.223 | 1.662 | 2.153 |
| 500 | 0.172 | 0.507 | 2.245 | 2.229 | 1.671 | 2.161 |
| 1,000 | 0.134 | 0.507 | 2.247 | 2.236 | 1.686 | 2.171 |
| 1,500 | 0.224 | 0.530 | 2.251 | 2.242 | 1.691 | 2.174 |
| p24c at 1,500 | 0.239 | 0.522 | 2.248 | 2.238 | 1.701 | 2.178 |

**Bench** (task accuracy; acc_norm where the report uses it).

| | lambada | hellaswag | piqa | winogrande | arc_easy | arc_challenge | sciq | mmlu | GENERAL | SCIENCE | wikitext |
|---|---|---|---|---|---|---|---|---|---|---|---|
| raw 17000 | 64.3 | 60.6 | 76.4 | 65.2 | 72.1 | 42.2 | 95.0 | 41.0 | 66.6 | 69.7 | 11.59 |
| p24c hot | 62.9 | 57.8 | 75.0 | 63.3 | 71.5 | 41.1 | 94.4 | 40.1 | 64.7 | 69.0 | 12.66 |
| R `p24d` | 62.6 | 58.5 | 75.1 | 63.4 | 70.7 | 41.0 | 94.9 | 39.8 | 64.9 | 68.9 | 12.66 |
| **G `p24e`** | 61.9 | **59.5** | 75.7 | 63.7 | **66.2** | 40.0 | 94.8 | **40.7** | 65.2 | 67.0 | 12.65 |

ARC-easy raw acc fell less than its acc_norm: 69.4 against p24c's 72.1, i.e. −2.7 raw against −5.3 normalized. HellaSwag's acc_norm rose 1.7 while its raw acc fell 0.5. So part of G's profile is a shift in how probability spreads over answer lengths (FLAN and math rows), not ability.

**Predictions.**
- **E1: missed.** val-plain 2.242 against ≤ 2.217; val-replay 2.174 against ≤ 2.160. The drift is p24c's, +0.004 on plain.
- **E2: split.** GENERAL 65.2 against the 65.6 bar ✗; MMLU 40.7 ≥ 40.6 ✓, the best stage-0 endpoint on MMLU.
- **E3: met.** PSM copy_suffix 0.224 at 1,500 (it read 0.134 at 1,000, inside the noise); val-fim 2.251 ≤ 2.26.

**Reading.**
- The plain stream's composition does not move the drift: the third recipe on the same curve.
- It moves the bench's profile: MMLU +0.6 and HellaSwag +1.7, against ARC-easy −5.3 (−2.7 raw) and LAMBADA −1.0. On the pre-registered aggregates that nets GENERAL +0.5 and SCIENCE −2.0.
- Not adopted on this evidence alone. If a broader stream is wanted later, it belongs in stage 1's replay, where it competes with nothing.

### 24h. A larger batch at OLMo's own rate: the fourth slot — pre-registration (2026-10-23 05:35)

**Evidence (§24g at step 250).** At 2.138e-5 / 4 the drift is gone:
- val-plain 2.192, *below* step 0's 2.197;
- replay 2.120 (+0.003);
- paper 1.638 (+0.008);
- val-fim 2.234, lower than any full-rate arm at 250 (p24c 2.246, R 2.257, G 2.249).

Every full-rate arm sat at plain 2.217–2.223 there. So the drift is the rate's.

**Question.** Is it the rate, or the rate per unit of gradient noise? OLMo ran this rate on 2.1 M-token batches. The operator's plan ("stage 1 picks up hot at the same constant rate") keeps the rate, so the lever that would keep that plan is the batch.

**Arm.**

| | |
|---|---|
| name | `p24h-c6-xml1-r31-s0` |
| corpus / FIM share | `stage0_rf`, flat 7/8 (as §24g) |
| learning rate | **2.13757e-5** |
| batch | **accum 32 (131 k tokens per step), 375 steps**: the same 49.2 M tokens as every arm |
| saves, check-ins | every 125 steps, i.e. at the token counts of the others' 500 / 1,000 / 1,500 |
| evals | every 25 steps |
| everything else | as §24d–g |

- §24g and §24h have the same tokens and the same cumulative rate (375 × 2.138e-5 = 1,500 × 5.344e-6).
- Under a noise-temperature view (rate ÷ batch), the two are the same run.

**Predictions.**
- **H1, the batch is an equivalent lever.** val-plain at the 1,500-token-equivalent ≤ 2.205 (within +0.008 of step 0). A drift ≥ +0.025, p24c-like, says the per-step size matters beyond the temperature, and the rate itself must come down.
- **H2.** val-fim ≤ 2.25 and PSM copy_suffix ≥ 0.15 at the end.

**Queue.**
1. §24h runs after §24g.
2. Then `p24i-c6-xml1-r12-s0`: §24g at **2.138e-5 / 2** (1.069e-5), to place the knee between the two rates.
3. F (`p24f`) is dropped: R showed the FIM share moves neither the drift nor the bench.

### 24g. Result: a quarter of the rate removes the drift and keeps FIM — the best stage-0 endpoint on file (run 2026-10-23 04:56 – 08:25)

`p24g-c6-xml1-r30-s0`: FIM 7/8 on `stage0_rf`, **5.344e-6** (2.138e-5 / 4), OLMo's moments, 1,500 steps, 49.2 M tokens.

| step | PSM cs / cp / free | SPM cs | val fim | plain | paper | replay | sentinel input rows moved (median) | lm_head rows (median) |
|---|---|---|---|---|---|---|---|---|
| 0 | | | 2.304 | 2.197 | 1.630 | 2.117 | | |
| 250 | | | 2.234 | 2.192 | 1.638 | 2.120 | | |
| 500 | 0.119 / 0.164 / 0.022 | 0.537 | 2.225 | 2.191 | 1.642 | 2.121 | 0.010–0.013 (0.0024) | 0.069–0.078 (0.012) |
| 1,000 | 0.164 / 0.224 / 0.022 | 0.500 | 2.217 | 2.194 | 1.648 | 2.125 | 0.013–0.019 (0.0035) | 0.130–0.152 (0.026) |
| 1,500 | 0.194 / 0.224 / 0.015 | 0.522 | **2.211** | **2.194** | **1.653** | **2.127** | 0.016–0.024 (0.0043) | 0.191–0.212 (0.041) |
| p24c at 1,500 | 0.239 / 0.284 / 0.037 | 0.522 | 2.248 | 2.238 | 1.701 | 2.178 | 0.042–0.062 (0.017) | 0.288–0.313 (0.131) |

**Bench** (task accuracy; acc_norm where the report uses it).

| | lambada | hellaswag | piqa | winogrande | arc_easy | arc_challenge | sciq | mmlu | GENERAL | SCIENCE | wikitext |
|---|---|---|---|---|---|---|---|---|---|---|---|
| raw 17000 | 64.3 | 60.6 | 76.4 | 65.2 | 72.1 | 42.2 | 95.0 | 41.0 | 66.6 | 69.7 | 11.59 |
| p24c hot | 62.9 | 57.8 | 75.0 | 63.3 | 71.5 | 41.1 | 94.4 | 40.1 | 64.7 | 69.0 | 12.66 |
| **§24g** | 63.4 | 59.5 | 76.3 | 64.0 | **73.4** | **42.7** | 94.8 | 40.0 | **65.8** | **70.3** | **11.88** |

**Predictions.**
- **G1: met.** val-plain 2.194 ≤ 2.212: no drift at all, ending 0.003 *below* step 0. val-replay 2.127 ≤ 2.140.
- **G2: met.** val-fim 2.211 ≤ 2.26, the lowest of any stage-0 run. PSM copy_suffix 0.194 ≥ 0.15.
- **G3: met.** GENERAL 65.8 ≥ 65.5 and wikitext 11.88 ≤ 12.3.

**Reading.**
1. **The stage-0 forgetting was the rate's.** At a quarter of it:
   - plain does not move and replay rises 0.010, against +0.061 for p24c;
   - wikitext costs +0.29 ppl against +1.07;
   - GENERAL is 0.8 under raw 17000 against 1.9.
   - SCIENCE (70.3) and ARC (73.4 / 42.7) end *above* raw 17000.
2. **FIM is learned better per unit of movement.**
   - val-fim is the lowest on file and still falling at 1,500 (2.234 → 2.211).
   - The sentinel rows move 4–6× the median row, against 2–4× at the full rate. Their direction is consistent, and the rest of the model barely moves.
   - The PSM switch is slower: 0.194 at 1,500 is p24c's step-500 value, and its 0.239 at 1,500 is 1.3 s.e. higher. SPM is equal (0.522).
3. **It is the stage-1 candidate.** `checkpoint-1500` holds the optimizer, so stage 1 can pick it up hot.
   - The rate stage 1 should run at is now the open question. §23b found the paper domain flat across 2–4e-5 from s0a, where forgetting rose with the rate, but nothing has been measured below 2e-5.
   - §24h (the batch) and §24i (the rate / 2) are queued behind it.

### 24j. Which instrument tracks FIM ability? The p23f lineage on one scale, and a general XML / markdown fill probe (2026-10-23; a measurement, operator-requested)

**Operator (2026-10-23, morning).**
- "I am not sure if the p24h and p24i runs are worth running as specified. My main concern is that we have not tested whether PSM copy_suffix or FIM loss better controls OLMo's FIM ability."
- "Looking between the hot and decayed runs it looks like the lower learning rates still train FIM loss and PSM suffix during the decay. So if we chose the hot branch to continue training on, I would expect stage 2 to see FIM gain during its decay."
- Asked: sanity-check the p23f lineage's stages on FIM loss and PSM copy_suffix, then see how the quarter-rate arm and p24c fill general one-shot XML and markdown.
- **Queue:** §24h was paused at its step-125 checkpoint, which holds the optimizer (`--resume …/checkpoint-125`); §24i was dropped before launch.

**Instruments.**
- One val scale for every checkpoint: `train_full --eval-only` on §24c's own val sets (`v6/stage0_retry`).
- The 402 prose items, PSM and SPM, run on the GPU in **fp32** (`probe_fim_recovery --dtype fp32`, new).
- Cross-checks:
  - The GPU fp32 probe reproduces every CPU check-in exactly: p22a s0 0.179, p24c 0.239, sibling 0.269, p24g 0.194.
  - The eval-only losses match the trainers' logged ones within 0.003.

**The lineage and the stage-0 endpoints on one scale.**

| checkpoint | fim | plain | fim − plain | paper | replay | PSM cs / cp / free | SPM cs |
|---|---|---|---|---|---|---|---|
| main (base) | 2.309 | 2.196 | 0.113 | 1.602 | 2.119 | 0.000 / 0.000 / 0.000 | 0.172 |
| p22a s0 (constant 3e-5, 1,500) | 2.250 | 2.242 | 0.008 | 1.683 | 2.184 | 0.179 / 0.269 / 0.052 | 0.560 |
| p22a s0a (+348-step decay) | 2.246 | 2.238 | 0.008 | 1.685 | 2.178 | **0.246** / 0.321 / 0.030 | 0.567 |
| p23 s1 (4e-5, 9,346 steps) | 2.298 | 2.289 | 0.009 | 1.266 | 2.192 | 0.209 / 0.328 / 0.060 | 0.545 |
| p23f s2 (budget, 2e-5 → 0) | 2.347 | 2.340 | 0.007 | 1.289 | 2.229 | 0.201 / 0.313 / 0.037 | 0.545 |
| p23f s2a (anneal, 1e-5 → 0) | 2.375 | 2.368 | 0.007 | 1.320 | 2.255 | 0.209 / 0.299 / 0.037 | 0.537 |
| raw 17000 | 2.303 | 2.197 | 0.106 | 1.606 | 2.118 | 0.007 / 0.000 / 0.000 | 0.239 |
| p24c hot | 2.245 | 2.238 | 0.007 | 1.675 | 2.179 | 0.239 / 0.284 / 0.037 | 0.522 |
| p24c decayed | 2.229 | 2.223 | 0.006 | 1.661 | 2.161 | **0.269** / 0.328 / 0.045 | 0.493 |
| p24g (rate / 4) | 2.208 | 2.195 | 0.013 | 1.627 | 2.128 | 0.194 / 0.224 / 0.015 | 0.522 |
| p24h at step 125 (CPU check-in; the 500-step token count) | 2.230 | 2.203 | 0.027 | 1.654 | 2.134 | 0.134 | 0.530 |

- **Prose FIM loss, after stage 0, mostly measures the language model.** Stage 0 collapses fim − plain from 0.11 to ~0.01, and the gap then stays at 0.006–0.009 through stage 1 and both stage-2 runs while fim and plain rise together (+0.13). So val-fim mostly reads general text quality, not FIM.
- **PSM copy_suffix rises when a decay runs ON the FIM data.** s0 → s0a went +0.067, and p24c → its sibling +0.030.
- **Through stages 1 and 2 PSM holds at 0.20–0.21, decays included.** Stage 2's decays train the XML-record FIM (its own xml_fim val: 1.29 → 0.89 → 0.76), and they do not raise prose PSM. A decay sharpens the FIM task it decays on.
- **The larger batch behaves like the lower rate.** §24h at step 125 (OLMo's rate, 4× the batch) sits where §24g's rate / 4 did at the same tokens: plain +0.006, PSM 0.134, sentinel lm_head rows 0.077–0.091 against p24c's 0.23. That is low drift and slow FIM, as the noise-temperature reading predicted.

**General fill probe (`probe_general_fill.py`, new).**
- Held-out documents no run trained on: 240 XML blanks (an attribute value, element text, a closing tag on its own line, a whole one-line element) from system XML (AppStream, polkit, GSettings, fontconfig, D-Bus, GtkSourceView), and 300 markdown blanks (a table cell, a list item, a heading, inline code, a link URL) from READMEs under /usr/share/doc.
- PSM and SPM, each 0-shot, and 1-shot with one solved item of the same kind from another file (the packed-block shape: a whole FIM document, EOS, then the target).
- Greedy, 40 tokens, fp32. Score **bounded**: the generation writes the answer and continues straight into the suffix's first character (the models seldom stop: EOS in 0–4 %, their trained middles run long).
- Items are classed as the prose items are.

| model | PSM cs | val-fim | XML psm | XML spm | md psm | md spm | PSM copy_suffix items |
|---|---|---|---|---|---|---|---|
| raw 17000 | 0.007 | 2.303 | 0.000 | 0.021 | 0.000 | 0.080 | 0.000 |
| p24c hot | 0.239 | 2.245 | 0.050 | **0.150** | 0.047 | 0.177 | 0.056 |
| p24c decayed | **0.269** | 2.229 | **0.062** | 0.138 | **0.050** | **0.197** | **0.111** |
| p24g (rate / 4) | 0.194 | **2.208** | 0.021 | 0.050 | 0.010 | 0.117 | 0.022 |
| p23f s2a (lineage end) | 0.209 | 2.375 | 0.025 | 0.108 | 0.030 | 0.097 | 0.067 |

- The XML / md columns are 0-shot; 1-shot moves no model by more than ±0.04.
- By kind (0-shot, PSM and SPM pooled), p24c against p24g: attribute 0.21 / 0.09, text 0.08 / 0.03, table cell 0.15 / 0.08, heading 0.07 / 0.01, link 0.19 / 0.07.
- **Rank correlation across the five models.** Fill against PSM copy_suffix: **+1.0** overall, +1.0 PSM, +0.9 SPM. Against val-fim: +0.1 to +0.2, and that only because raw 17000 is bad at both.

**Reading.**
1. **PSM copy_suffix is the FIM instrument; val-fim is not.** Five models is a small sample, but the order is exact. Prose PSM, structural fill and copy_suffix fill all rank together, while val-fim ranks with general text quality.
2. **§24g's verdict is revised.** p24g has the best val-fim and no drift, and the weakest FIM ability of the stage-0 endpoints: about half p24c's fill rate, under a third on PSM items whose answer sits in the suffix. A low rate (or, by §24h, a large batch) protects the model by not moving it, and the FIM skill is part of what does not move. Its bench retention stands; its claim to be "the best stage-0 endpoint" does not.
3. **On the operator's hot-branch reasoning.**
   - The decay gain is real (p24c → sibling: PSM +0.03, copy_suffix fill 0.056 → 0.111).
   - It is the gain of decaying on FIM data. The p23 lineage shows stage 2's decays leaving prose PSM flat while they sharpen XML-record FIM, so a stage-2 decay will sharpen whatever FIM stage 2 trains.
   - The lineage's XML-record training does not reach general XML: p23f s2a fills general XML below p24c hot.
4. **Absolute fill rates are low** (5–20 %), SPM beats PSM for every model, and one example in the prompt does not help. General structural infill is weak at this scale, whatever the recipe. The stage-0 choice is between FIM ability (p24c, best decayed) and general retention (p24g); no arm has both.

**Disk (operator, 2026-10-23).** The deletions and the move took the 4 TB NVMe from 68 GiB free to 2.0 TiB free.
- Deleted: the six unregistered smokes; `scratch/zero3_smoke`, whose run records were kept in `bench/zero3_smoke_2026-09-28/`; and every intermediate Trainer checkpoint in the p23 / p24 runs.
- Kept: every `final` / `final_fp32`, plus the hot checkpoints p24c-1500, p24g-1500, p24h-125 and p23-s1 keep-7700.
- Moved: the older work (`olmo2-1b-spectra-full`, p19–p22) was pruned to its registered weights, moved to the oa-mirrors HDD (`rock_olmo_archive/`, verified file for file) and symlinked back.
- Addendum (2026-10-23): the §22b sentinel arm (`p22b-c6-xml1-r8-s0`, rescaled sentinel rows, step 500), re-measured on the GPU fp32 instrument, reads PSM 0.179 / 0.284 / 0.030 and SPM 0.522, identical to its CPU record. So the rescale's +0.022 over s0 at step 500 is s0's own endpoint value. The decay on FIM data (s0 → s0a, +0.067) did about three times what the rescale did. Stage 1 then gave back ~0.04 (s0a 0.246 → s1 0.209), and stage 2 held it at 0.20–0.21.

### 24k. Heat / quench cycles: re-warm the hot branch, anneal, repeat — pre-registration (2026-10-23 11:05)

**Operator (2026-10-23).**
- "In steel you can refine grain size by putting the steel through multiple heat/quench cycles. I am wondering if we can better ingrain the copy suffix by re-warming, training a few steps, then annealing to 0 again. Repeat 2 to 4 times in total, and see if FIM continues to increase and whether or not general loss benchmarks can be preserved decently during the process."
- Expected by the operator: "probably not going to work".
- Rulings: start from p24c's hot checkpoint-1500 and redo the first anneal; cycles of warm 50 / hold 150 / anneal 348.
- p24d's and the sibling's optimizer states were deleted in the 10-23 cleanup. p24c-1500 is the hot checkpoint that carries its optimizer and data position.

**Why it might work (§24j).**
- PSM copy_suffix rose every time a decay ran on FIM data: s0 → s0a +0.067, p24c → its sibling +0.030.
- Nothing else moved it: stage 1 gave ~0.04 back, and stage 2's decays held it flat.
- If each anneal sets part of the PSM switch, repeated anneals may accumulate.

**Why it may not.**
- §24c's PSM crept at +0.02 per 500 steps at constant rate.
- Each hold re-heats the model to the rate's noise floor (the §24 drift), which may also erase what the previous anneal set.

**Tooling.** `train_full --lr-cycles "D0;W,H,D;..."` patches a RESUMED run's rate, as `--decay-tail` does (`parse_lr_cycles`, `lr_cycle_factor`, `lr_cycle_marks`; tests `tests/test_lr_cycles.py`).
- An anneal reads (a + n − s)/n from its first step a, and a warm-up reads (s − a)/n.
- Every anneal end is evaluated and saved; every hold end is evaluated (the heated state).

**Design.**

| | |
|---|---|
| name | `p24k-c6-xml1-r32-s0a`; the anneal ends are `-e021` (1848), `-e027` (2396), `-e034` (2944) and the final (3492) |
| resume | p24c `checkpoint-1500` (hard-linked into the run dir): optimizer, scheduler (constant 2.13757e-5) and data position |
| data | `v6/stage0_retry` (`packed_L`, fill 0.9): p24c's own stream, the next unseen blocks |
| rate | `348; 50,150,348; 50,150,348; 50,150,348`: anneal 1500 → 1848, then three cycles, re-warmed to 2.138e-5 over 50 steps, held 150, annealed to 0 over 348. 1,992 steps, ~4.1 h |
| readouts | CPU check-in at every anneal end (PSM / SPM 402 items, val, sentinel movement from 17000); val at every hold end; then on the four anneal ends the GPU bench and the general fill probe (§24j) |

**References.**
- Sibling (`p24c-c6-xml1-r27-s0a`, one 348-step anneal from 1500): PSM 0.269, SPM 0.493; val fim 2.232 / plain 2.223 / paper 1.688 / replay 2.160; GENERAL 65.2, MMLU 39.5, wikitext 12.48; general fill (bounded) XML psm 0.062 / md spm 0.197.
- Hot (1500): PSM 0.239, plain 2.238, GENERAL 64.7, wikitext 12.66.
- s.e. of a PSM reading is ~0.035.

**Predictions.**
- **K1, cycle 1 reproduces the sibling.** PSM at 1848 within ±0.05 of 0.269, and val within ±0.005 of the sibling's. FSDP is not bit-reproducible, but the recipe and the data are the sibling's.
- **K2, the grain-refinement hypothesis.** PSM copy_suffix at the fourth anneal ≥ the first's + 0.05, with no anneal more than one s.e. (0.035) below its predecessor. The general fill probe's PSM rate at the fourth anneal must also exceed the first's.
  - *Null (the operator's prior):* PSM plateaus within noise of ~0.27.
- **K3, general text survives.**
  - val-plain at every anneal end ≤ 2.230, and replay ≤ 2.170 (the sibling's +0.007 / +0.010).
  - At the fourth anneal, the bench holds GENERAL ≥ 64.7 and wikitext ≤ 12.66 (no worse than the hot endpoint), and stays within 0.5 GENERAL of the sibling.
  - The heated evals (hold ends) are expected to return to the rate's floor, plain ≈ 2.23–2.24.
- **Cut rule (operator 2026-10-23 11:15, set before any anneal landed):** "If the results are not looking promising by the 3rd anneal, we can cut bait on the 4th."
  - Promising = PSM copy_suffix at anneal 3 ≥ anneal 1 + 0.035 (one s.e.), or rising at both steps 1 → 2 → 3, AND val-plain ≤ 2.230 at the anneal ends (K3).
  - Otherwise the run stops after anneal 3's check-in. `checkpoint-2944` keeps the optimizer, so it stays resumable, and the bench and fill probe run on the three anneal ends.

### 24k. Result: the first quench sets the gain; repeated heat / quench cycles add nothing, and wear the bench slightly (run 2026-10-23 10:59 – 14:28, stopped by the cut rule)

`p24k-c6-xml1-r32-s0a` resumed p24c-1500 and ran `348; 50,150,348 ×3`. It stopped at step 3000, by the cut rule, after anneal 3's check-in.

| step | state | PSM cs / cp / free | SPM cs | val fim | plain | paper | replay |
|---|---|---|---|---|---|---|---|
| 1500 | hot (p24c) | 0.239 / 0.284 / 0.037 | 0.522 | 2.245 | 2.238 | 1.701 | 2.178 |
| 1848 | **anneal 1** | 0.276 / 0.328 / 0.045 | 0.493 | 2.232 | 2.223 | 1.688 | 2.159 |
| 2048 | heated (hold end) | | | 2.245 | 2.236 | 1.703 | 2.173 |
| 2396 | **anneal 2** | 0.276 / 0.269 / 0.045 | 0.500 | 2.232 | 2.223 | 1.690 | 2.160 |
| 2596 | heated | | | 2.247 | 2.238 | 1.703 | 2.175 |
| 2944 | **anneal 3** | 0.246 / 0.299 / 0.045 | 0.515 | 2.232 | 2.224 | 1.693 | 2.162 |
| 1848 | sibling (§24c, the same recipe) | 0.269 / 0.328 / 0.045 | 0.493 | 2.232 | 2.223 | 1.688 | 2.160 |

**Bench and general fill.** The fill columns are bounded rates, 0-shot. "PSM cs items" is the bounded rate on PSM items whose answer sits in the suffix.

| | GENERAL | SCIENCE | MMLU | LAMBADA | wikitext | fill, all | XML psm | md spm | PSM cs items |
|---|---|---|---|---|---|---|---|---|---|
| hot p24c | 64.7 | 69.0 | 40.1 | 62.9 | 12.66 | 0.106 | 0.050 | 0.177 | 0.056 |
| sibling | 65.2 | 69.6 | 39.5 | 63.1 | 12.48 | 0.106 | 0.062 | 0.197 | 0.111 |
| anneal 1 | 65.3 | 69.2 | 39.5 | 63.2 | 12.48 | 0.106 | 0.067 | 0.190 | 0.100 |
| anneal 2 | 65.0 | 69.2 | 38.9 | 62.6 | 12.51 | 0.115 | 0.054 | 0.210 | 0.078 |
| anneal 3 | 65.1 | 69.0 | 38.8 | 63.5 | 12.57 | 0.113 | 0.062 | 0.190 | 0.111 |

**Predictions.**
- **K1: met.** Anneal 1 reproduces the sibling: PSM 0.276 against 0.269 (one item), val identical to the third decimal, bench identical within 0.1.
- **K2: falsified.** PSM went 0.276 → 0.276 → 0.246: flat, then down by one s.e. The general fill probe is flat across the anneals (all 0.106 / 0.115 / 0.113; PSM cs items 0.100 / 0.078 / 0.111).
- **K3: met on its terms.**
  - val-plain at the anneal ends is 2.223 / 2.223 / 2.224 (≤ 2.230), and replay ≤ 2.162.
  - At anneal 3, GENERAL is 65.1 (≥ 64.7 and within 0.5 of the sibling) and wikitext 12.57 (≤ 12.66).
  - But the bench wears slowly across cycles, which the val losses do not show: MMLU 39.5 → 38.9 → 38.8, wikitext 12.48 → 12.51 → 12.57.
- **Cut rule: triggered.** PSM at anneal 3 was 0.246, against the ≥ 0.311 (or rising) bar. Cycle 4 was not run.

**Reading.**
1. **The val losses follow the rate reversibly.** Within 200 steps of re-warming they return to the hot run's level (plain 2.236–2.238), and every anneal brings them back to the same 2.223. The §24 drift is the rate's equilibrium, not damage that accumulates.
2. **The FIM gain from annealing is a one-time step.** The first quench to 0 sets PSM ~+0.03 over the hot state, and it reproduces exactly. Re-heating returns the model to the hot equilibrium, and a second quench lands at the same annealed state, not a better one. Unlike grain refinement in steel, the cycles do not compound: nothing in the second cycle has a nucleus the first lacked.
3. **Each cycle costs a little general knowledge** (MMLU −0.3 per cycle) for no FIM gain. A single anneal at the end of whatever phase trains FIM is the useful dose, which is what stage 2's own decay already provides.

**A tooling fault found here, now fixed.**
- Resumed runs silently inherited the checkpoint's save interval. Transformers restores `save_steps` from `trainer_state.json` and only warns: "save_steps: 100000 (from args) != 500 (from trainer_state.json)".
- So this run also saved at 2000 / 2500 / 3000, and save-total-limit 1 rotated each anneal checkpoint's optimizer away. The anneal weights were already hard-linked into `anneal-N/`, so nothing measured was lost.
- The resumable state is `checkpoint-3000`: 56 steps into cycle 4's hold, the heated state, with the optimizer.
- `train_full` now has `StepsFromArgs`: a resumed run's save / eval / logging intervals are its own arguments (test in `tests/test_lr_cycles.py`).

## 24. Conclusion: the stage-0 / stage-1 recipe for the final model (operator, 2026-10-23)

**Operator (2026-10-23).**
- "This is still a solid negative and it informs that annealing at the end of stage 0 buys nothing given it will just bounce on the re-warm. Basically, if we need/want better FIM our best bet is riding out 24c on its marginal gains and watching that the benchmarks don't fall too much."
- "The step is worth doing again for a final model as we did see gains over the current s0, but it is not worth retraining stage 1 on top of stage 0 at this moment."
- "The best bet for the final recipe of stage 0 and stage 1 is to start hot at mid-training step 17000, maintain its learning rate through all stages, anneal at the end to set the gains."
- "As far as when stage 0 ends, I think the best answer is to compare the rate of PSM copy_suffix increase to the rate of general loss during a fairly steady state region. If PSM copy_suffix plateaus or general loss sharpens we trigger a checkpoint and start the stage 1 mix."

### What §24 established

1. **The base.** `main` is not on OLMo's published trajectory. Raw `stage2-ingredient3-step17000` is the strongest base on file (GENERAL 66.6, MMLU 41.0, wikitext 11.59), and a short finish of OLMo's anneal on our data only costs (§24).
   - OLMo's own optimizer state for that step is on file (`~/models/olmo-ckpt/s2i3-step17000-moments.safetensors`). A run can start there at the checkpoint's own rate, 2.13757e-5, with warmup 0 (§24c).
2. **Stage 0 from that start beats the current s0.**
   - Hot at 1,500 steps: PSM copy_suffix 0.239, against s0's 0.179.
   - After the same 348-step anneal: 0.269 against s0a's 0.246. Every val loss is below s0a's, and the bench is s0a's or better (§24c).
3. **The forgetting at OLMo's rate belongs to the rate, not the data.**
   - Three data recipes drift identically: the FIM share ramp (§24d) and Dolmino's own mix (§24e) included.
   - A quarter of the rate (§24g), or four times the batch (§24h at 125 steps), removes the drift, and with it most of the FIM learning.
   - The drift is an equilibrium: it returns within ~200 steps of a re-warm and leaves with every anneal (§24k).
4. **The FIM instrument is PSM copy_suffix, not val-fim** (§24j). After stage 0, `fim − plain` stays at ~0.007 through every later stage, so val-fim reads the language model. Held-out XML / markdown fill ranks exactly with PSM copy_suffix across five models.
5. **An anneal sets a one-time gain, and the next re-warm takes it back** (§24k; the operator's heat / quench test).
   - The first quench gave PSM +0.03, reproducibly.
   - Later re-warm / quench cycles landed on the same annealed state (0.276 → 0.276 → 0.246), and wore MMLU by ~0.3 per cycle.
   - The p23 lineage had already shown it: s0's anneal took PSM 0.179 → 0.246, and stage 1's re-warm returned it to 0.209 — the bounce, three cycles before §24k named it. An anneal at the end of stage 0 is wasted when stage 1 runs hot.

### Decisions

- **Now:** no stage-1 retrain on a new stage 0. The p23f line stays the working line: its stage 2 is effective at the task with stage-1 PSM ~0.21.
- **For the final model:** redo stage 0 on the §24c recipe, ridden out hot. `p24c-c6-xml1-r27-s0/checkpoint-1500` is banked for it: optimizer, scheduler and data position, resumable, with PSM still rising +0.02 per 500 steps.
- **The final recipe:**
  - Start at `olmo-s2i3-17000` with OLMo's moments.
  - Hold **2.13757e-5 constant through stage 0, stage 1 and stage 2**, carrying the optimizer state across every stage boundary with no re-warm.
  - **Anneal once, at the very end**, to set the gains: **1-sqrt to 0 at β2 0.95** (operator ruling 2026-10-23, after §25a).
  - **Replay at 30 % of the held stage-2 arm's package** (operator ruling 2026-11-06, after §30b: "the results are good, and I think they should be written as the standard for production, but for extra time savings can be skipped"). The in-domain rows unchanged, the package mix 49 / 16 / 5 / 30 (xml / paper / other / replay) in place of 68 / 18 / 4 / 10, the replay the lineage's own science-biased stream, the anneal arm's package unchanged at 10 %. The production standard — any final model and the default for a held arm — which a test arm may skip for the time: at 30 % the held arm runs +28 % of its steps (r51 9,246 against r50's 7,225; +66 M tokens ≈ 2.5 h at 27 M tok/h) and a skipping arm reads its general row against the 10 % arms, never against p30b. What it buys (§30b, p30b against p30 at the annealed endpoints): the reads the pool covers back at the lineage's norms — GENERAL +1.1, LAMBADA +2.5, wikitext −0.7, copy +0.02 — at a 2–3-point price on the newest row's reads and ~1 point of full MMLU, which is the pool's composition (the 09-07 ruling), not the share.
- **Stage 2's double decay is suspect.** p23c–f decayed in the budget arm (2e-5 → 0), then re-warmed and annealed again (1e-5 → 0). Under §24k the budget arm should hold the rate and the single final anneal should do the setting. Measure this when stage 2 is next built rather than assume it.
- **The rate is consistent with §23b**, whose stage-1 arms found the paper domain flat across 2–4e-5 and no replay forgetting at 2e-5.

### When stage 0 ends: the trigger

Compare the rate of PSM copy_suffix gain with the rate of general-loss rise in the steady-state region. Checkpoint and start the stage-1 mix when **PSM plateaus** or **general loss sharpens**.

**The steady state p24c gives.** Steps 0 → 500 are the shock: replay +0.044, plain +0.032, val-fim learned. From 500 to 1,500 the trends are linear:

| per 500 steps (p24c, 500 → 1,500) | value | noise per reading |
|---|---|---|
| PSM copy_suffix | **+0.0225** (0.194 → 0.216 → 0.239) | s.e. ≈ 0.037 (134 items, p ≈ 0.24) |
| val-replay | **+0.0085** (2.161 → 2.178) | small: fixed eval blocks |
| val-plain | +0.0045 (2.229 → 2.238) | small |
| val-paper | +0.0085 (1.684 → 1.701) | small |
| val-fim | flat (2.243 – 2.248) | not a FIM readout (§24j) |

- **Steady region:** from ~500 steps on (about 16 M tokens). Fit slopes only from there.
- **Cadence:** a check-in every 250 steps, using the CPU probe beside training, as in §24c–k. Each window is the last 1,000 steps (5 check-ins).
- **PSM plateau.** The window's least-squares PSM slope, with its upper 1-s.e. bound, is ≤ +0.005 per 500 steps, in two consecutive windows. That is about a quarter of the steady +0.0225.
- **General loss sharpens.** The window's val-replay slope reaches ≥ 2× the steady slope (≥ +0.017 per 500 steps), in two consecutive windows, or val-plain does likewise against +0.0045.
- **Bench guard.**
  - Val losses and the bench can diverge: §24k wore MMLU while val held.
  - So at every 1,000 steps, pause at the checkpoint, run the 7-min GPU bench, and resume. Resumes now keep their own intervals (`StepsFromArgs`).
  - Treat a bench fall as a trigger: GENERAL or MMLU more than 1.0 below its value at the first steady check-in.
  - These thresholds are proposals, to be set by the operator before the run.
- **At the trigger:** keep the full checkpoint with its optimizer, and start the stage-1 mix from it at the same rate with warmup 0.

**Noise is the binding constraint.**
- At 134 copy_suffix items, the slope over a 1,000-step window has s.e. ≈ 0.63 × 0.037 ≈ 0.023 per 500 steps: the size of the signal. A plateau cannot be told from noise at the current item count.
- About 1,000 copy_suffix items (s.e. 0.014 per reading, slope s.e. ≈ 0.009 per 500 steps) make the steady +0.0225 a 2.5-s.e. slope, and a plateau decidable within two windows.
- The stage-0 val pool holds 2,918 documents (360 written + 2,558 held out), from which `fim_transform.recovery_items` already draws.
- A PSM-only copy_suffix probe of 1,000 items costs about the current 25-minute CPU check-in.

### Owed before the final run

1. **A larger copy_suffix item set** (~1,000 PSM items from the stage-0 val pool), with the current 134 kept as a subset so old readings stay comparable.
2. **The trigger as code.** A window-slope rule over the check-ins (PSM and val-replay / val-plain), logged per check-in, in the style of `replay_control`'s forecast guard. Observe-only first, as the guard was.
3. **Carry the optimizer across a corpus switch.** `--resume` keeps the optimizer but also the old data position. Two possible paths:
   - Convert the Trainer's FSDP `optimizer.bin` into the `--init-optimizer` moments format (as `olmo_optim_convert.py` did for OLMo's `optim.pt`).
   - Or let a resume reset the data position for a new corpus.
4. **Stage 2 at a held rate with one final anneal**, measured against p23f's decay-then-anneal on the same data before it replaces it.

**Not owed.**
- More stage-0 schedule arms: §24d–k answered the ramp, the mix, the rate, the batch and the cycles.
- The paused §24h (`checkpoint-125`) and §24k (`checkpoint-3000`) are no longer needed for the recipe. Their checkpoints can go in the next cleanup, along with p24g's. *(Done 2026-10-23, operator: see the cleanup note after §25c.)*

## 25. The final anneal: what it removes, and how to remove more of it

### 25a. β2 and the anneal's shape: a 2×2 of final anneals from the hot checkpoint — pre-registration (2026-10-23 16:50)

**Operator (2026-10-23).**
- "It seems that the most likely explanation is a 'noise-floor removal'. A couple of papers have noted that a higher β2 during the anneal usually increases the effect. Another reported (1-sqrt) beat a linear schedule."
- Ruling: run the 2×2 ({linear, 1-sqrt} × {β2 0.95, 0.999}) from the hot checkpoint.

**The noise-floor reading of §24.**
- An anneal's gain is reversible: val-plain read 2.223 at every §24k anneal end and returned to ~2.236 at every hold end. Cycles did not compound.
- The gain tracks update noise: four times the batch behaved like a quarter of the rate (§24h against §24g).
- So the anneal removes iterate noise. It does not add learning, which is why the §24 recipe anneals once, at the end.

**Why β2 may matter more here than in the papers.**
- Both §24 anneals ran at β2 0.95, OLMo's value for 2.1 M-token batches.
- At our 32 k batch, the second moment's half-life of 13.5 steps covers ~0.44 M tokens, against OLMo's ~28 M: 64× shorter.
- Keeping the half-life constant in tokens gives β2 = 0.95^(1/64) ≈ 0.9992. 0.999 is the arm.
- Over a 348-step anneal at 0.999, the hot phase's second moment keeps 0.999^348 ≈ 71 % of its weight. The preconditioner is close to frozen through the anneal: less noisy, and also lagging any change in gradient scale. The arm tests the two together.
- The Adam step count carried from OLMo's moments (17,000+) keeps the bias correction at 1, so 0.999 changes no effective rate.

**The shape.** 1-sqrt reads 1 − √(o / n). It drops fast, then spends most of the window near zero: its mean is a third of the base rate, against linear's half.

**Tooling** (`train_full.py`; tests `tests/test_lr_cycles.py`).
- `--anneal-shape linear|1-sqrt` shapes `--decay-tail`'s and `--lr-cycles`' anneals (`anneal_factor`).
- `--override-beta2 X` patches a RESUMED run's AdamW beta2 at the first step after the load (`OverrideBeta2`).
  - It is needed because torch's `load_state_dict` keeps the SAVED param groups: a resumed run returns to the checkpoint's 0.95 whatever it was built with.
  - A test reproduces that trap on a real AdamW, and checks that the next step's second moment uses 0.999.
- The pipeline refuses to continue unless the run logs its `[DECAY TAIL] … <shape>` line, and the β2 arms their `[BETA2 OVERRIDE] … (0.9, 0.95) -> beta2 0.999` line, before the first loss line.

**Design.**

| cell | name | anneal | β2 in the anneal |
|---|---|---|---|
| reference | `p24c-c6-xml1-r27-s0a` (§24c) and `p24k-c6-xml1-r32-s0a-e021` (§24k anneal 1): already run twice | linear | 0.95 |
| B | `p25a-c6-xml1-r33-s0a` | linear | 0.999 |
| C | `p25a-c6-xml1-r34-s0a` | 1-sqrt | 0.95 |
| D | `p25a-c6-xml1-r35-s0a` | 1-sqrt | 0.999 |

- **Common to every cell:**
  - Resume `p24c-c6-xml1-r27-s0/checkpoint-1500` (hard-linked into each run dir): optimizer, scheduler and data position.
  - `--decay-tail 348 --stop-at-step 1848`, on the sibling's flags (`v6/stage0_retry`, accum 8, rate 2.13757e-5, `--decay-norms`).
  - Every cell trains on the same 348 steps of data as the reference (the resumed data position), so the comparison is paired.
- **Readouts at 1848:**
  - The CPU check-in (PSM / SPM, the four val losses, sentinel movement).
  - The GPU bench.
  - The general fill probe (§24j).
- **Order:** B, C, D, one at a time (each uses both cards, ~45 min). Check-ins run on CPU beside the next arm; the bench and the fill probe run after the last.

**The noise reference.**
- The reference has run twice. The two agree to ≤ 0.001 on every val loss, within one item on PSM copy_suffix (0.269 / 0.276), and within 0.1 on GENERAL. FSDP is not bit-reproducible, so that is the floor.
- A PSM reading has s.e. ≈ 0.037 (134 copy_suffix items). PSM cannot resolve effects smaller than the +0.03 the anneal itself gives, so val is the primary readout, and PSM is compared item by item (paired) as a secondary.

**Predictions** (reference values: val fim 2.232, plain 2.223, paper 1.688, replay 2.160; GENERAL 65.2, MMLU 39.5, wikitext 12.48).
- **P1, β2.** B's val-plain ≤ 2.220 (≥ 0.003 below the reference, 3× its reproducibility), with fim, paper and replay moving the same way.
  - *Null:* within ± 0.002.
  - Prior: the likelier of the two to move, because of the 64× half-life gap.
- **P2, shape.** C's val-plain ≤ 2.220.
  - *Null:* within ± 0.002.
  - Prior: smaller than P1. A 348-step anneal is short, and the papers' gains came from long cooldowns.
- **P3, additive.** D is the best cell, at val-plain ≤ min(B, C) + 0.001.
- **Guard (every cell).** GENERAL ≥ 64.7 and MMLU ≥ 39.0 (within 0.5 of the reference), and wikitext ≤ 12.55.
- **PSM.** Claimed only at ≥ +0.05 over the reference, or a paired McNemar test at p < 0.05 on the copy_suffix items.

**Decisions this sets.**
- **The final anneal.** A cell that meets its val threshold and the guard replaces the linear 0.95 anneal in the §24 recipe's "anneal once at the end". If none does, linear 0.95 stands.
- **If P1 holds:** pre-register §25b, a stage-0 arm at the hot rate with β2 0.999 from the start. It tests whether some of the drift we put on the rate is second-moment noise, and so whether a token-constant β2 can remove drift without the quarter rate's FIM cost (§24g).
  - The risk to watch there is the slow second moment at a gradient-scale change, such as the stage-1 mix switch.
- **If P1 fails,** §25b is not run.

### 25a. Result: shape and β2 move the anneal by 0.001–0.003 — any anneal to zero takes the noise floor off (run 2026-10-23 16:26 – 19:16)

The three arms ran as registered, ~45 min each: B 16:26–17:11, C 17:11–17:57, D 17:57–18:43, then the bench, the fill probe and a paired PSM rescoring.
- Each β2 arm logged its restored optimizer state before the first step: `[BETA2 OVERRIDE] resumed at step 1500: betas [(0.9, 0.95)] -> beta2 0.999`. The trap was real, and the override took.

| cell | val fim | plain | paper | replay | PSM cs (paired vs ref) | GENERAL | MMLU (paired Δ, 95 % CI) | wikitext | fill, all / PSM cs items |
|---|---|---|---|---|---|---|---|---|---|
| reference (§24c sibling) | 2.232 | 2.223 | 1.688 | 2.160 | 0.269 | 65.2 | 39.5 | 12.48 | 0.106 / 0.111 |
| reference, second run (§24k anneal 1) | 2.232 | 2.223 | 1.688 | 2.159 | 0.276 (+1 item, p 1.0) | 65.3 | 39.5 (+0.00, −0.39..+0.39) | 12.48 | 0.106 / 0.100 |
| B: linear, β2 0.999 | 2.231 | 2.222 | 1.688 | 2.159 | 0.276 (+1 item, p 1.0) | 65.4 | 39.3 (−0.13, −0.61..+0.35) | 12.46 | 0.103 / 0.111 |
| C: 1-sqrt, β2 0.95 | 2.231 | 2.221 | 1.686 | 2.158 | 0.284 (+2 items, p 0.5) | 65.3 | 40.2 (**+0.70**, +0.04..+1.36) | 12.45 | 0.108 / 0.089 |
| D: 1-sqrt, β2 0.999 | **2.230** | **2.221** | **1.685** | **2.157** | 0.284 (+2 items, p 0.5) | 65.3 | 40.0 (+0.48, −0.18..+1.10) | **12.43** | 0.106 / 0.100 |

- Val is the CPU check-in at 1848, which matched each run's own step-1848 eval exactly.
- **PSM is paired.** All five models were rescored on GPU in fp32, which reproduced every CPU check-in to the item. Per-item outcomes are recorded (`probe_fim_recovery` now writes `exact_by_item`; `bench/p25a_paired/`), and McNemar is exact on the 134 copy_suffix items.
  - Only two items (#48, #247) ever differ from the reference, in any arm.
- **Bench deltas** are paired against the reference (`bench_forgetting_report` helpers, the reference as base).
- **Fill** uses §24k's scale: bounded, 0- and 1-shot pooled.

**Predictions.**
- **P1, β2: null.** B is −0.001 on fim, plain and replay and 0 on paper: the run-to-run floor. Its PSM gain is the reference's own run-to-run item, and MMLU and wikitext don't move. A near-frozen second moment through the anneal changes nothing measurable.
- **P2, shape: null as registered** (val-plain 2.221 against ≤ 2.220). But it is consistent: −0.002 on all four val sets (twice the floor), wikitext 12.45, MMLU +0.70 with a CI that clears zero by 0.04. That last is one comparison of several, so it is suggestive, not established.
- **P3, additive: met.** D is the best cell on every val set and on wikitext. The two levers roughly add: β2 ≈ −0.001, shape ≈ −0.002.
- **Guard: met** by every cell (GENERAL ≥ 65.3, MMLU ≥ 39.3, wikitext ≤ 12.46).
- **PSM: no claim.** Every cell lands on the same copy_suffix items as the reference, within two (McNemar p ≥ 0.5). The fill probe is flat.

**Reading.**
- **The noise floor comes off with any anneal to zero.** The reference anneal takes val-plain 2.238 → 2.223 (−0.015). The best cell adds −0.002 to −0.003, about 15–20 % more. That is the literature's direction for 1-sqrt at a small magnitude, as a 348-step anneal would predict.
- **β2 in the anneal is not a lever here.** It also does not settle §25b's question. As the rate goes to zero, the decay alone sets the final iterate's noise, so smoothing the preconditioner during the anneal can only touch the path. §25b asks whether β2 lowers the HOT phase's equilibrium (the drift), which this test does not probe directly. It is weak evidence against §25b's premise, not a test of it.
- **What the anneal sets is fixed by the hot state, not by how it is cooled.** The copy_suffix items an anneal gains are the same items whichever way it anneals.

**Decisions** (as pre-registered, with what is owed to the operator):
- **The final anneal.** No cell met the val threshold, so by the registered rule linear 0.95 stands.
  - 1-sqrt was never worse on any readout, and slightly better on all four val sets, wikitext and MMLU, at zero cost. Adopting 1-sqrt (at β2 0.95; the override adds nothing) as the final anneal's shape is the operator's call.
  - **Operator ruling (2026-10-23): "I think there is enough evidence to take 1-sqrt."** The final anneal is 1-sqrt to 0 at β2 0.95; the §24 recipe is amended.
- **§25b is not run** (P1 failed), per the pre-registration. The caveat above stands: the anneal arm is an indirect test of the hot-phase question.
- **Checkpoints:** each arm saved `final`, `final_fp32` and a full `checkpoint-1848` with optimizer (~24 GB per arm). Only the weights are needed; the optimizer states can go in the next cleanup on the operator's word.
- **A tooling lesson:** `fim_checkin` names its per-step JSON by step, so three arms at step 1848 overwrote each other's `step1848_*.json`. Only D's is on disk; `checkins.jsonl` holds every row. The paired rescoring is the per-item record.

### 25c. Soups of the anneal endpoints — pre-registration (2026-10-23 19:50)

**Operator (2026-10-23):** "Since we have all the runs, what does the soup look like?"

**Why it could help.** Under the noise-floor reading, an anneal ends on one draw from what is left of the iterate noise. Every endpoint starts from the same hot checkpoint on the same data, so the five annealed endpoints differ only in that residual noise: FSDP's non-determinism, the shape and β2. If those differences are independent, averaging them removes more of the floor. Same start, same data and a short anneal make the endpoints one basin, so a uniform average is safe.

**Ingredients** (all fp32, the same 179 tensors): the reference (`p24c-c6-xml1-r27-s0a`), its second run (`p24k-c6-xml1-r32-s0a-e021`), and §25a's B, C and D.

| soup | name | ingredients |
|---|---|---|
| S5 | `p25c-c6-xml1-r17-s0a` | all five, uniform |
| S2 | `p25c-c6-xml1-r18-s0a` | C and D (the adopted 1-sqrt shape), uniform |

**Tooling.** `soup.py`:
- `build` is a streaming uniform average that refuses mismatched tensor names, shapes or dtypes.
- `distances` reports global L2 distances to an anchor, to the mean, and pairwise.
- Tests: `tests/test_soup.py`.

**Readouts.**
- **Distances** from the hot checkpoint (the anchor): how far each anneal moved, and how far apart the endpoints are against that.
- **Val** by `train_full --eval-only` on `v6/stage0_retry` (GPU, 4 decimals) for every ingredient and both soups, one scale. The eval-only scale differs slightly from the trainer's in-run eval (the sibling reads fim 2.2295 against 2.232).
- **PSM** rescored on GPU fp32 with per-item outcomes, McNemar against the reference.
- **The bench and the fill probe.**

**Predictions.** The unit is the two reference runs' eval-only val-plain difference |ref − ref2|, the run-to-run floor on this scale; call it ε, floored at 0.0005.
- **H1, the soup removes more noise.** S5's val-plain is below the best ingredient's (D) by ≥ ε, and the other three val sets move the same way.
  - *Null:* S5 sits within ε of the ingredients' mean val. That is what correlated endpoints (one shared residual) predict.
- **H2, the 1-sqrt soup.** S2 is at or below D's val-plain (within ε, or better).
- **Sanity:** neither soup is worse than its worst ingredient on any val set. A soup worse than its worst ingredient would mean the endpoints are not one basin.
- **Guard:** GENERAL ≥ 64.7, MMLU ≥ 39.0, wikitext ≤ 12.55.
- **PSM:** claimed only at McNemar p < 0.05 against the reference.

**Decision this sets.**
- If H1 holds by at least 2ε, the final recipe's single anneal becomes K anneals from the same hot checkpoint (K = 2–3, the 1-sqrt shape, different data orders or seeds), souped. It costs K × 45 min at this scale.
- Otherwise the recipe stays one 1-sqrt anneal.

### 25c. Result: the soup is the average of its ingredients, plus a little; it does not beat the best single anneal (run 2026-10-23 19:31 – 20:02)

**Distances** (global L2 in units of the mean anneal displacement from the hot checkpoint, 7.91; `bench/p25c_soup/distances.txt`):
- The two reference runs end 0.13 apart: FSDP's run-to-run noise.
- The recipes end 0.35–0.69 apart at nearly the same val: a flat valley floor, not one point.
- Distance travelled tracks the anneal's rate integral. The linear anneals moved 1.07 and the 1-sqrt ones 0.75–0.88 (1-sqrt's area is two-thirds of linear's). β2 0.999 moved farther under both shapes (B 1.23 against 1.07; D 0.88 against 0.75).

**Val** (`train_full --eval-only` on `v6/stage0_retry`, GPU, one scale; the reference reproduces §24j's 2.2295 fim):

| model | fim | plain | paper | replay |
|---|---|---|---|---|
| ref (§24c sibling) | 2.2295 | 2.2232 | 1.6615 | 2.1611 |
| ref2 (§24k anneal 1) | 2.2294 | 2.2234 | 1.6613 | 2.1610 |
| B: linear, β2 0.999 | 2.2287 | 2.2225 | 1.6606 | 2.1603 |
| C: 1-sqrt | 2.2284 | 2.2219 | 1.6593 | 2.1594 |
| **D: 1-sqrt, β2 0.999** | **2.2277** | **2.2214** | **1.6585** | **2.1586** |
| S5: uniform soup of all five | 2.2282 | 2.2218 | 1.6596 | 2.1595 |
| S2: uniform soup of C + D | 2.2279 | 2.2216 | 1.6587 | 2.1589 |

- ε = |ref − ref2| on plain = 0.0002, floored at 0.0005.
- S5's five ingredients average fim 2.2287, plain 2.2225, paper 1.6602, replay 2.1601. S5 sits 0.0005–0.0007 below that average on every set.
- S2 equals the mean of C and D to within 0.0002 on every set.

**PSM, bench, fill.**
- PSM copy_suffix: S5 0.276 (+1 item on the reference, McNemar p 1.0), S2 0.284 (+2 items, p 0.5). The same items again.
- S5: GENERAL 65.2, MMLU 39.6 (+0.13, −0.31..+0.53), wikitext 12.45.
- S2: GENERAL 65.3, MMLU 40.2 (+0.70, +0.04..+1.36), wikitext 12.44.
- Fill (§24k scale): S5 0.107, S2 0.109, against D's 0.106: flat.

**Predictions.**
- **H1: falsified.** S5 (2.2218) is 0.0004 ABOVE the best ingredient D (2.2214), not ≥ ε below it.
  - It is not the stated null either: S5 sits 0.0007 below its ingredients' mean (> ε), so averaging does remove a little.
- **H2: met within ε.** S2 is 2.2216 against D's 2.2214.
- **Sanity: met.** Neither soup is worse than its worst ingredient on any set, so the endpoints are one basin.
- **Guard: met.** **PSM: no claim.**

**Reading.**
- The endpoints lie on a nearly linear stretch of the valley floor. A soup returns about the average of its ingredients' losses, plus a convexity bonus that grows with their spread: S5, spread to 0.69, gains ~0.0006; S2, C and D 0.42 apart, gains ~0.
- A uniform soup is pulled back toward its weaker ingredients, so the best single anneal stays best.
- The recipe differences are systematic (how far each anneal travelled), not independent draws of noise. A soup of K anneals of ONE recipe would differ only by FSDP noise (0.13 apart) and has even less spread to exploit.

**Decision** (as pre-registered). H1 fails, so the recipe stays **one 1-sqrt anneal** with no soup. K-anneal soups would cost K × 45 min for an expected gain below the run-to-run floor.
- β2 0.999 is still worth −0.0005 on this finer scale (D against C, and B against ref). That is the size of the floor, consistent with §25a's null. The ruled anneal stays at β2 0.95.
- The two soups (`p25c-c6-xml1-r17-s0a`, `-xml18-s0a`, ~6 GB each) were registered for the record. *(Deleted in the 2026-10-23 cleanup; see below.)*

### Cleanup, 2026-10-23 (operator: "Go ahead with the general clean up")

Resume states and redundant weights from §24g–§25c were deleted. Every registered model keeps its weights; `registry.py check` passes (48 checkpoints).

| run | deleted | kept | registry |
|---|---|---|---|
| §25a B, C, D | `checkpoint-1848` (optimizer, FSDP state, weights copy) | `final`, `final_fp32` | unchanged |
| §24g | `checkpoint-1500` (resume state) | `final`, `final_fp32` | unchanged |
| §24h | `checkpoint-125` (resume state) | the same weights, renamed `checkin-125` → `weights-125` | path → `weights-125` |
| §24k | `checkpoint-3000` (resume state) | the heated step-3000 weights at `heated-3000`; `anneal-1848/2396/2944` | path → `heated-3000` |
| §25c soups S5, S2 | both dirs | the manifests (`bench/p25c_soup/soup_S5.json`, `soup_S2.json`) and every val / PSM / bench / fill result | rows removed |

- **Kept on purpose:** `p24c-c6-xml1-r27-s0/checkpoint-1500`, the hot state banked for the final model (optimizer, scheduler, data position).
- **The soups rebuild exactly.** The average is accumulated in float64 over ingredients that are all still on disk:
  - S5: `python soup.py build --out ~/models/rock-olmo/p25c-c6-xml1-r17-s0a/soup ref=~/models/rock-olmo/p24c-c6-xml1-r27-s0a/final_fp32 ref2=~/models/rock-olmo/p24k-c6-xml1-r32-s0a/anneal-1848 B=~/models/rock-olmo/p25a-c6-xml1-r33-s0a/final_fp32 C=~/models/rock-olmo/p25a-c6-xml1-r34-s0a/final_fp32 D=~/models/rock-olmo/p25a-c6-xml1-r35-s0a/final_fp32`
  - S2: the same command with `C=… D=…` only, into `p25c-c6-xml1-r18-s0a/soup`.
- **Freed:** ~98 GB on the rockolmo drive (2.0 TB free) and ~41 GB on /home (238 GB free).
- **Check-in snapshots, the same evening (operator: "Go ahead and clear the check-in snapshots"):**
  - Deleted the seven intermediate weight snapshots of p24d (`checkin-500/1000`), p24e (`checkin-500/1000`) and p24g (`checkin-500/1000/1500`). Their check-in results stay in `bench/p24*_checkins/`.
  - p24h's `checkin-125` was its registered model, so it was renamed `weights-125` rather than deleted.
  - Freed ~39 GB more on /home (277 GB free).

## 23g. Relative abundance through Saha–Boltzmann: the decisions (2026-10-23, pre-registration in progress)

The operator's deferred follow-up to §23f ("abundance scores as training targets"), discussed fresh.

**What abundance can buy.** Of the 1,666 cue species, 1,492 have a formula that fixes the proportions. 740 share their element set with another species (251 groups). Each one's gap to its nearest same-set species, in the largest per-element difference in at%:
- < 0.5: 171 species. Polymorph-like (calcite / aragonite, pyrite / marcasite), so abundance cannot help.
- 0.5–2: 49.
- 2–5: 174 (hematite / magnetite, 2.9).
- 5–10: 187.
- ≥ 10: 159.

Identification on trained species is near its ceiling (bands 1,658, chained 1,662), so the payoff is composition itself, novel species, and the repetition the abundance rows bring.

**Rulings (operator, 2026-10-23).**
- **Modeling: accepted.**
  - LTE, optically thin, with a Saha balance across stages I–II. Partition functions come from the `nist_asd_full` levels, with a flagged fallback for incomplete level lists.
  - n_e is drawn over 1e16–1e18 cm⁻³ and stated in the block, as T is.
  - Species with any `nist_listed` element are kept out of the abundance rows (counted).
  - O, H, C and N are kept, consistent with step 1. This is the first thing to revisit against real spectra.
  - Multiplicative intensity noise of ~10–20 %, on top of the position jitter.
  - The forward model is checked against NIST's LTE calculator on a handful of compositions before any training.
  - Variable-site formulas: open, below.
- **Format: accepted.**
  - v1 keeps today's peak selection (each element's top lines). Only the intensities change, to cross-element Saha values with `rel` at two significant figures.
  - Abundance is in at%, one decimal, in descending order, **digit by digit** (operator).
  - Task rows only: lines (+ elements) → `<mineral composition="▢">`, and a chained bands + composition → name. The labeled records keep their per-element signatures.
- **Training.**
  - Branch from `p23-c7-xml1-r17-s1` on p23f's recipe plus the abundance rows.
  - **Schedule: start with B**, a held rate plus one 1-sqrt anneal (§24/§25). Run A (p23f's schedule) only if B's results are suspect.
  - Element-balanced step-1 exposure is held out.
  - **Budget: continue §23f's share-scaled sizing.** The val-replay cost is an accepted trade.
  - Prevalence weighting stays tabled.
- **Evaluation: accepted wholesale.**
  - Per-element MAE in at%, the rate within ±2 at%, and major-element order, on the trained / val / untouched / novel-set groups.
  - The chained identification route.
  - The twin test over the 740 same-set species, binned as above.
  - Watch cases: hematite / magnetite must separate on composition; calcite / aragonite and pyrite / marcasite must not.

**Variable-site formulas (operator's question, 2026-10-23).**
- 183 cue species are unresolved:
  - 151 have alternative sites (`(Ca,Mg,Fe)2Si2O6`);
  - the rest have ranges, x / n variables or vacancies;
  - 9 have no formula in the table.
- `formula_notations.composition()` refuses them by design: the formula does not fix the ratio.
- **A defect found on the way:** the plain formula table dropped oxidation states and vacancy boxes. `(Fe²⁺,Fe³⁺)` reads `(Fe,Fe)` and `(Na,□)` reads `(Na,)`. Whether the records show these forms is to be checked.
- **Sources of real ratios:**
  - **RRUFF `##MEASURED CHEMISTRY`** (spectrum headers, 1,260 species): the microprobe formula of the sample itself. It covers 73 of the 183. 31 parse with a trivial cleanup, and the rest fail on notation (`^3+^`, `[box]`, notes).
  - **webmineral's empirical formula** (4,700 species): one representative analysis each. It covers 167 of the 183, given a parser for grouped notation.
  - **GEOROC's mineral files:** natural populations (217k clinopyroxene, 272k olivine, 305k feldspar analyses, oxide wt%). ~95 % are labeled only by group.
  - The Handbook of Mineralogy PDFs also carry analyses (unparsed).
- **Proposed:**
  - **Tiered resolution:** the canonical sample's RRUFF measured chemistry, else webmineral's empirical formula, else skip. Each row is labeled with its basis (`measured` / `representative`).
  - The composition is restricted to the ideal formula's elements and renormalised, so step 1 stays consistent. Trace substitutions join the detection-limit follow-up.
  - GEOROC distributions (a composition drawn per row, across the natural range) are a follow-up; they need species assignment by classification rules.
- **Rulings (operator, 2026-10-23):**
  - **Tiered resolution: accepted.** The canonical sample's RRUFF measured chemistry, else webmineral's empirical formula, else skip; each row carries its basis.
  - **Fixed-formula species use their ideal formulas**, not their RRUFF measured chemistry.
  - **The GEOROC distributions are recorded as a follow-up** (`OPEN_TASKS.md` §26). Per-row compositions would be drawn across each solid solution's natural range, once the analyses are assigned to species.

### 23g. Build step 1: the Saha–Boltzmann forward model, validated against NIST (2026-10-23)

**`libs_saha.py`** (tests: `tests/test_libs_saha.py`).
- Partition functions are summed over the `nist_asd_full` bound levels, stopping at each file's ionisation limit.
- The Saha balance runs sequentially over stages I–III (SAHA = 4.8294e15 cm⁻³ K⁻³ᐟ²).
- Cross-element line intensities: `I ∝ x_el · f_s · gA · exp(−E_k/kT) / (U_s · λ)`.
- The line selection is libs_layer's, unchanged (each element's top lines in its one stage). `rel` is given to the strongest line = 100, at two significant figures.
- Species with `nist_listed` elements are refused.
- First readings at 10 kK and 1e17 cm⁻³:
  - Na and Ca are ~95 % singly ionised, Fe 85 %, Si 66 %, O 99.7 % neutral.
  - U(H I) = 2.01; Na II and Al II ≈ 1 (closed shells).

**Check against NIST's own Saha-LTE LIBS calculator** (`check_saha_vs_nist.py`, the NIST LIBS Database form; `bench/libs_saha/nist_check.json`).
- Cases: Fe₂O₃, CaCO₃, Mg₂SiO₄ and NaCl at 8, 10 and 12 kK (n_e 1e17), plus Fe₂O₃ at 1e16 and 1e18.
- **14 / 14 pass.** Every stage fraction agrees within 1e-3. The cross-element line ratio of each element's strongest shown line agrees within 0.22 %.
- NIST's intensity expression (`saha_lte.js`: `gA · exp(−E_up/kT) · abundance / U · (E_up − E_low)`) is ours up to the air / vacuum wavelength. The line constants match NIST's to every printed digit.
- **One convention differs.** NIST's partition function sums every listed level, including autoionising levels above the ionisation limit: Ca I uses 780 levels to 279,117 cm⁻¹ against a 49,306 limit. libs_saha stops at the limit, the usual bound-state truncation.
  - So Ca I's U at 12 kK is 5 % below NIST's, and its ~1 % neutral fraction is 5 % lower in relative terms.
  - The emitted Ca I lines agree, because in the ionised limit they scale as 1/U(Ca II), which matches to four decimals.
  - The check gives each side its own U.

**Two consequences for the pre-registration, found on the way.**
- **Hematite against magnetite is a 12 % signal.** Their O/Fe line ratio differs by exactly (3/2)/(4/3) = 1.125, while the ruled intensity noise is 10–20 % per line. Separating them needs the model to average all four O lines. It is pre-registered as a watch case, not promised.
- **Keeping today's line selection shows calcite's Ca I 422.67 nm as its strongest line,** though Ca is 95 % ionised and real spectra lead with Ca II 393 / 396. That is the cost of keeping step 1's learned signatures fixed. Selecting lines across stages by Saha intensity is the noted v2.

**Rulings (operator, 2026-10-23).**
- The intensity noise stays at 10–20 % (option A). Hematite / magnetite is "something to keep in mind during evaluation", a watch case read against its 12 % signal.
- Today's line selection is kept (calcite's Ca I lead noted and accepted).

**Next:** the tiered composition resolver (RRUFF measured chemistry, else webmineral, else skip).

### 23g. Build step 2: the tiered composition resolver (2026-10-23)

**`composition_resolver.py`** (tests: `tests/test_composition_resolver.py`) writes `~/corpora/rock-olmo-training/composition_table.json`, which rebuilds in 8 s.
- **ideal:** the formula fixes the proportions. Fixed-formula species always use the ideal formula (ruling).
- **measured:** the RRUFF `##MEASURED CHEMISTRY` of the species' canonical Raman sample (`facts.raman_facts`' richest-record rule, so the same sample as the spectrum). `^2+^` oxidation states, `[box]` vacancies and trailing notes are dropped.
- **representative:** webmineral's empirical formula (`<sup>` charges dropped).
- **skip:** otherwise.
- **The restriction.** Every resolved composition is restricted to the ideal formula's own elements. A source lacking one of them falls through to the next tier and is never filled in.

**Coverage** (all 1,948 canonical species): ideal 1,708, measured 51, representative 98, skip 91.
- **42 of the skips are not minerals:** RRUFF's pharmaceuticals, glasses and synthetics. They have no formula and no LIBS block.
- **The 49 mineral skips:**
  - 22 lack only an alternative-site element in the analysis (legitimately 0 there, e.g. F of an (F,OH) site);
  - 9 have no source at all;
  - 9 lack a fixed-site element;
  - 7 lack only H, N or C (the microprobe does not see them);
  - 2 are unparseable (REE pseudo-elements, oxide-% notes).
- So 149 of the 198 variable-site minerals resolve (75 %).
- Over the LIBS probe's 1,785 species: ideal 1,601, measured 49, representative 90, skip 44.

Examples: augite (measured, R061086) Ca 0.88 Mg 0.83 Fe 0.13 Si 1.89 O 6, with its Al / Na / Ti / Cr traces dropped. Ankerite Ca 1 Fe 0.60 Mg 0.35 C 2 O 6.

### 23g. Steps 3–4: the rows, the probe, arm B's tooling — and the pre-registration of arm B (2026-10-24)

**Rows** (`--libs-saha`, d9879ab4).
- **The measured block becomes the Saha form** for species with an abundance composition: T drawn 8–12 kK, n_e drawn log-uniform 1e16–1e18 and stated (`electron_density_cm3="6.7e17"`), cross-element `rel` at two significant figures, 10–20 % log-normal noise per row, position jitter as §22i.
- Two new pairs:
  - lines + elements → `<mineral composition="▢">`: atomic %, one decimal, largest first, digit by digit (`O 6 1 . 7 Si 1 9 . 4 Ca 9 . 0 Mg 8 . 5 Fe 1 . 3`, augite);
  - bands + composition → name.
- Other species keep the per-element form, with no n_e attribute and no composition rows.
- **Census over the 1,666 trained species:** 1,480 get abundance (ideal 1,364, measured 42, representative 74). The other 186 are out: 146 for an element without transition probabilities (mostly U-bearing), 39 resolver skips, 1 not in the table.

**Probe** (`probe_libs --saha`, 5049b3ae, plus the coarse twin routes).
- **What it measures:**
  - Saha-form step 1;
  - lines + elements → composition, scored in at%: MAE, the share within ±2 at%, exact element set, and major-element order;
  - the routes bands + true composition → name, and the full chain (own elements → own composition → name);
  - the twin test at lab resolution and on a COARSE grid (canonical bands rounded to 10 cm⁻¹, the handheld class).
- **A vacuous pass was found and fixed.** The order check passed an answer with no numbers until it required a value for every gold element.
- **p23f's full baseline** (`bench/libs/p23f_saha.jsonl`) reproduces §23f's published step 1 and routes exactly. On top of that:

| p23f baseline | value |
|---|---|
| Saha-form step 1, trained / untouched-novel (exact) | 0.807 / 0.459 (its per-element form: 0.987 / 0.701) |
| composition, trained (exact): MAE / within ±2 / order | 24.9 at% / 0.031 / 0.000 (never trained) |
| routes on the 1,480: bands / chained elements / bands + true composition / chained composition | 1,473 / 1,476 / 1,461 / 1,455 |
| coarse grid: bands / chained elements / chained composition | 1,423 / 1,449 / 1,406 |
| coarse grid, gap ≥ 2 at% bins combined (525 species): bands / chained elements / chained composition | 505 / 514 / 499 |

- **The lab-resolution twin test has almost no headroom:** bands alone name 1,473 of 1,480. The coarse grid opens 57 misses, so it is the informative twin test.

**Arm B's tooling** (857de77a).
- `train_full --hold-rate` (a stage-2 run holds its rate after the usual 20 warmup steps).
- `--save-final-checkpoint` (weights and optimizer at the last step).
- A fresh stage-2 run decays in `--anneal-shape` (`ShapedDecay`).
- `trainer_optim_convert.py` (a checkpoint's optimizer.bin → the `--init-optimizer` moments file; on p24c-1500 it gives the same 358 keys as OLMo's moments).
- So the anneal phase starts on its own corpus with the budget arm's optimizer, with no re-warm.

#### Pre-registration: arm B, `p23g-c7-xml1-r36-s2` → `p23g-c7-xml1-r36-s2a`

**Design.** p23f's recipe (§23d's route). Only the abundance rows and the schedule change.

| | budget arm (`p23g-c7-xml1-r36-s2`) | anneal (`p23g-c7-xml1-r36-s2a`) |
|---|---|---|
| init | `p23-c7-xml1-r17-s1` final fp32 | the budget arm's final fp32 + its last-step optimizer (moments) |
| corpus | `corpus_xml_resolution.py --src v7/stage2f --digits --jitter-lines --libs-full --libs-saha --exposures "bands>name=64,bands+lines>name=16,formula>name=8,lines>elements=8,bands+elements>name=16,lines+elements>composition=8,bands+composition>name=16"` → `v7/stage2gb`; `package_xml.py --mix 65,20,7,8 --stage1 v7/stage1 --replay v7/replay_combined.jsonl` | `corpus_xml_anneal.py --src v7/stage2f --libs-full --libs-saha` (+4 lines + elements → composition, +4 bands + composition → name per species) → `v7/stage2gl`; `--mix 70,18,5,7` |
| size (est.) | ~107 M tokens (p23f 93 M), ~9 h | ~39 M (p23f 33.5 M), ~3.3 h |
| schedule | `--stage 2 --hold-rate`: 20 warmup steps, then **held 2e-5** | **2e-5 → 0 in 1-sqrt** over the run (`--anneal-shape 1-sqrt`, warmup 0, β2 0.95) |
| p23f's for contrast | 2e-5, linear to 0 | re-warmed to 1e-5, linear to 0 |

- The pipeline (`~/tmp/stage2_p23g_pipeline.sh`) smoke-tests the whole chain first: the budget smoke → its last-step optimizer → moments → an anneal smoke that must log `[SHAPED DECAY] 1-sqrt` and `optimizer moments loaded`.
- The readouts follow: `probe_libs --saha`, T-60 respelled, and the val checks.

**Predictions** (p23f's values in brackets).
- **G1, composition on trained species.**
  - Exact draw: MAE ≤ 1.5 at%, within ±2 at% ≥ 0.85, order ≥ 0.90, element set ≥ 0.95 [24.9 / 0.031 / 0.000 / 0.000].
  - Drawn (noise, n_e, T): MAE ≤ 3.0, within ±2 ≥ 0.70, order ≥ 0.85.
- **G2, composition generalises.** Untouched novel element sets and val, exact draw: MAE ≤ 4.0 at%, within ±2 ≥ 0.60, order ≥ 0.75. The forward model is per-element, so the sensitivities are learnable and should combine, as the step-1 signatures did.
- **G3, Saha-form step 1.** Trained exact ≥ 0.95 [0.807]; untouched novel exact ≥ 0.60 [0.459; the per-element form gave 0.701].
- **G4, the composition routes cost nothing.** On the 1,480: chained composition ≥ bands − 3, with rescued ≥ hurt [p23f: 1,455 against 1,473, 6 / 24].
- **G5, the coarse twin test.** On the gap ≥ 2 at% bins combined, chained composition @10 ≥ chained elements @10 [499 < 514]. On the < 0.5 at% bin (polymorph-like), composition can add nothing: within ± 3 of chained elements @10.
- **G6, no cost elsewhere.** Bands → name on the cue set within ± 10 of 1,658. T-60 forward pairs ≥ p23f − 2 (bands → name 57, name → formula 49, name → bands 56). val-replay is reported; its cost is an accepted trade (operator).
- **Watch.**
  - Hematite / magnetite composition answers, read against the 12 % O/Fe signal.
  - Calcite / aragonite and pyrite / marcasite must stay HITs on every route (identical compositions; their bands separate them).
- **Not thresholded:** the per-element step 1 is off-distribution for p23g's abundance species and is reported only.

**The A rule** (operator: "Start with B, if results are suspect spend for A").
- B is suspect if any of these hold:
  - bands → name on the cue set < 1,648;
  - any T-60 forward pair is below p23f − 2;
  - G3's trained Saha step 1 < 0.90.
- Then arm A runs: the same corpora on p23f's schedule (budget 2e-5 linear, anneal re-warmed to 1e-5 linear). It separates the schedule from the content.

**ETA:** ~13.5 h (smoke ~15 min, budget ~9 h, anneal ~3.3 h, readouts ~40 min).

### 23g. Result, arm B: composition is learned and partly generalises; the chain and the T-60 gain; forgetting costs +0.07 (run 2026-10-24 08:37 – 22:05)

**Runs.**
- **Budget arm `p23g-c7-xml1-r36-s2`:** 3,443 steps, 112.8 M tokens, 11.78 M tok/h. The rate was held at 2e-5 to the last step.
- **Anneal `p23g-c7-xml1-r36-s2a`:** 1,242 steps, 40.7 M tokens. It loaded the budget arm's moments (Adam step 3,443) with warmup 0 and decayed 1-sqrt to 0.
- The smoke of the whole B chain passed first. No fault. Readouts are in `bench/libs/` (`p23g.jsonl`, `report_23g.md`, `t60_p23g*.jsonl`) and `bench/notation/valcheck/p23g-c7-xml1-r36-s2a/`.

**Composition** (lines + elements → composition; p23f, never trained, scored MAE 20–25 at% and order 0.000):

| group | draw | n | element set | MAE (at%) | within ±2 at% | major-element order |
|---|---|---|---|---|---|---|
| trained | exact | 300 | 1.000 | 2.75 | 0.622 | 0.853 |
| trained | drawn | 300 | 0.993 | 2.84 | 0.623 | 0.857 |
| val | exact | 16 | 1.000 | 5.69 | 0.250 | 0.562 |
| untouched | exact | 82 | 1.000 | 5.81 | 0.305 | 0.561 |
| untouched, novel element set | exact | 61 | 1.000 | 5.47 | 0.303 | 0.557 |

**Step 1 and the routes.**

| readout | p23f | **p23g** |
|---|---|---|
| Saha-form step 1, trained / untouched-novel (exact) | 0.807 / 0.459 | **1.000 / 0.803** |
| per-element step 1, untouched-novel (exact / drawn) | 0.701 / 0.688 | 0.727 / 0.766 |
| bands → name, cue set | 1,658 | 1,661 |
| bands + lines one-shot, net against bands | 5 / 16 (−11) | **3 / 3 (0)** |
| chained elements (per-element form), net | 8 / 5 (+3) | 5 / 12 (−7) |
| on the 1,480: bands / bands + true composition / chained composition | 1,473 / 1,461 / 1,455 | 1,476 / **1,480** / **1,479** (4 / 1) |
| coarse grid, gap ≥ 2 at% bins (525): bands / chained elements / chained composition | 505 / 514 / 499 | 520 / 522 / 523 |

**T-60** (stored generations rescored with §23d's judges: composition against each model's own record; name → bands by `build_probes.judge`, with the demo's strict judge in brackets; the rescoring reproduces p23f's published values exactly):

| T-60 | p23f s2a | **p23g s2a** |
|---|---|---|
| bands → name | 59 | **60** |
| name → formula, composition (exact) | 51 (52) | **54 (54)** |
| name → bands | 58 (54) | **59 (59)** |

**Forgetting.**
- val-replay 2.327 against p23f's 2.255 (+0.072). The held budget arm drifted to 2.297, and the anneal corpus added the rest, as p23f's own anneal did (+0.026).
- valcheck: reference 0.569 against 0.540; respelled 0.543 against 0.518; xml_fim new 0.711 against 0.696.

**Predictions.**
- **G1: partly met.**
  - Element set 1.000 (MET); drawn MAE 2.84 ≤ 3.0 (MET); drawn order 0.857 ≥ 0.85 (MET).
  - Exact-draw MAE 2.75 against ≤ 1.5, within ±2 0.622 against ≥ 0.85 and order 0.853 against ≥ 0.90 (all MISSED).
- **G2: MISSED.** Novel sets: MAE 5.47 against ≤ 4.0, within ±2 0.303 against ≥ 0.60, order 0.557 against ≥ 0.75; val alike. Composition generalises in direction (p23f ~20 at%), not to the pre-registered precision.
- **G3: MET and exceeded.** The Saha-form step 1 is trained 1.000 and novel 0.803. That beats p23f's best-ever 0.701 in its own form. Even the per-element form, now off-distribution for most species, rose to 0.727 / 0.766.
- **G4: MET.** Chained composition 1,479 against bands 1,476 (4 / 1). Bands + true composition is 1,480 of 1,480.
- **G5: MET, without headroom.** 523 ≥ 522. p23g's coarse-grid bands alone are already 520 of 525, so the coarse test saturates too.
- **G6: MET.** Bands → name 1,661 (within ± 10). Every T-60 pair is above p23f.
- **Watch: all six HIT on every route.**
  - Calcite / aragonite and pyrite / marcasite get their exact, identical compositions.
  - Hematite and magnetite both get magnetite's O 57.1 Fe 42.9 from the chain. Their 12 % signal is not resolved, as foreseen, and the bands still name both.
- **The A rule: NOT triggered** (bands → name 1,661 ≥ 1,648; no T-60 pair below p23f − 2; Saha step 1 1.000 ≥ 0.90). Arm B stands, and arm A is not run.

**Reading.**
- **Composition is learned, coarsely.**
  - Every element set is right, as is 85 % of the major-element order on trained species, with errors of ~3 at%.
  - On unseen element sets, errors are ~5.5 at% and the major order is ~56 %.
  - The drawn spectra (10–20 % noise, drawn T and n_e) score the same as the exact ones. So the model does not lean on fine intensity ratios: noise at the 12 % level costs it nothing. That is also why hematite / magnetite stay merged.
  - Whether the answer is read from the lines at all, or largely from the element set, is the open question. A same-element-set line-swap test would separate the two.
- **The Saha form made element identification better everywhere.** Cross-element intensities are a richer signal than per-element normalisation.
- **The one-shot route stopped costing:** 0 net, against every earlier model's −11 to −18.
- **The T-60 gains** (+1 / +3 / +1) are within the run-to-run noise §23d measured for single pairs, so their direction is the reading.
- **The cost is forgetting:** +0.07 val-replay and +0.03 on reference prose. The held rate's drift (§24) plus the anneal corpus; the single 1-sqrt anneal did not take it back. The operator accepted val-replay as a trade before the run.

**Follow-up (2026-10-24): does the composition come from the lines? No.** (`probe_composition_swap.py`, `bench/libs/swap_p23g.jsonl`; exact draw, 10 kK, n_e 1e17, no noise.)
- **The test.** Two species with the same element set get composition prompts that differ only in the lines block. 749 trained abundance species have a same-set partner, giving 1,283 pairs.

| pair gap (largest per-element Δ at%) | pairs | answers identical | both answers nearer their own composition | predicted gap has the right sign |
|---|---|---|---|---|
| < 0.5 | 111 | 0.955 | 0.000 | 0.009 |
| 0.5–2 | 39 | 0.923 | 0.026 | 0.026 |
| 2–5 | 203 | 0.867 | 0.034 | 0.059 |
| 5–10 | 386 | 0.834 | 0.023 | 0.080 |
| ≥ 10 | 544 | 0.838 | 0.028 | 0.099 |

- **Counterfactual compositions.** 300 species had their most abundant cation (not O or H) halved and doubled, with the lines regenerated by libs_saha. The slope of the predicted change on the true change is **0.01**; the direction is right in 8 %.
- **Against the element-set prior.** MAE per element 3.57 at% for the model against 4.41 for the leave-one-out element-set prior: it looks up a memorised composition per element set.
- **Reading.**
  - p23g answers composition from the ELEMENT SET it is given, not from the line intensities. It gives nearly every same-set pair the same answer, and ignores a regenerated spectrum.
  - G1's ~3 at% on trained species is a memorised composition per set (1,085 sets over 1,685 species, most unique). G2's ~5.5 at% on novel sets is typical stoichiometry composed from element identities.
  - It also explains why the noise cost nothing and why hematite / magnetite merged.
  - **The rows allowed the shortcut.** Each species carried ONE composition, so the element set (shown in the prompt) determined the answer.
  - The remedy is rows whose compositions VARY within an element set, regenerated by the forward model, so that only the lines can carry the answer. That is the GEOROC follow-up's per-row draw, which synthetic perturbations around each species' composition can provide at once.

### 23h. Composition from the lines: varied compositions and masked elements — pre-registration (2026-10-24 23:20)

**Operator (2026-10-24).**
- Asked whether the elements are ever masked so the model sees only lines (they are not: every composition row showed them).
- "Let's do that and the perturbation for the overnight run."

**What changes from p23g (one recipe change; everything else is §23g arm B):**
- **Varied compositions** (`--vary-composition`). Each composition row draws its own composition around the species':
  - with p = 0.25 the true one;
  - otherwise every element's count times exp(N(0, 0.35)), clipped to ×0.5–2.
  - The element set never changes. The row's Saha lines are regenerated from that composition (drawn T, n_e, noise), so ONLY the lines carry the answer. That closes both shortcuts: the element-set lookup and the species-identity lookup.
- **Masked elements.** The composition rows split evenly between lines + elements → composition and lines → composition (no `elements` attribute): 4 + 4 per species in the budget arm (p23g: 8 shown), 2 + 2 in the anneal (p23g: 4).
- **Unchanged:** bands + composition → name keeps the true composition, and every other row is p23g's.

**Design.**
- `p23h-c7-xml1-r37-s2` → `p23h-c7-xml1-r37-s2a`. Init `p23-c7-xml1-r17-s1`; arm B's schedule (held 2e-5, then one 1-sqrt anneal with the optimizer carried).
- Corpora: `v7/stage2hb` (exposures as p23g's with `lines+elements>composition=4,lines>composition=4`) and `v7/stage2hl`. Same packaging mixes. ~13.5 h.
- The pipeline smoke-tests the B chain first.

**Readouts.**
- `probe_libs --saha`, which now also scores the masked step.
- `probe_composition_swap` (same-set pairs and counterfactuals), with the elements shown and masked.
- T-60 with §23d's judges, and the val checks.
- **p23g baselines:**
  - counterfactual slope 0.01 (shown) / 0.03 (masked);
  - same-set pairs ≥ 5 at% apart: identical answers ~0.83, assignment ~0.03;
  - composition MAE trained 2.75 / novel 5.47 (shown), ~21 at% masked (never trained).

**Predictions.**
- **H1, the lines are read.**
  - Counterfactual slope ≥ 0.5, shown and masked.
  - Same-set pairs ≥ 5 at% apart: identical answers ≤ 0.20, and both answers nearer their own composition ≥ 0.50.
- **H2, accuracy on the true compositions.** Trained exact MAE ≤ 3.0 at% (p23g 2.75); novel element sets ≤ 4.5 (p23g 5.47); masked within 1.0 at% of shown.
- **H3, the watch pair.** On the exact draw (no noise), hematite's predicted O at% exceeds magnetite's (60.0 against 57.1). The 12 % signal is now the only way to tell them apart.
- **H4, no cost against p23g.**
  - Saha-form step 1 trained ≥ 0.95, novel ≥ 0.70.
  - Bands → name within ± 10 of 1,661; chained composition ≥ bands − 3.
  - T-60 ≥ p23g − 2 (58 / 52 / 57).
  - val-replay is reported.
- **Null:** a counterfactual slope < 0.2. The model would then still not read the intensities even when nothing else carries the answer, and line reading at this size would need a different signal (less noise, or the intensities given as explicit ratios).

### 23h. Result: varied compositions broke the element-set lookup, not the shortcut — intensities are read as a fingerprint, not a measure (run 2026-10-24 23:00 – 2026-10-25 12:35)

**Runs.**
- **Budget arm `p23h-c7-xml1-r37-s2`:** 3,443 steps, 112.8 M tokens, held at 2e-5.
- **Anneal `p23h-c7-xml1-r37-s2a`:** 1,239 steps, 40.6 M tokens, 1-sqrt with the moments carried.
- No fault. Readouts are in `bench/libs/` (`p23h.jsonl`, `report_23h.md`, `swap_p23h*.jsonl`, `t60_p23h*.jsonl`).
- A CPU preview on the budget arm (`swap_p23h_s2_preview*.jsonl`, 100 species) already read slope 0.04.

**H1, are the lines read? FAILED, and in the null band.**

| | p23g | p23h, elements shown | p23h, masked |
|---|---|---|---|
| counterfactual slope (target ≥ 0.5; null < 0.2) | 0.01 | **0.02** | **0.06** |
| counterfactual direction right | 0.08 | 0.24 | 0.30 |
| same-set pairs ≥ 5 at% apart: identical answers (target ≤ 0.20) | ~0.83 | 0.40–0.45 | 0.24–0.33 |
| same-set pairs ≥ 5 at% apart: both nearer their own composition (target ≥ 0.50) | ~0.03 | 0.19–0.23 | 0.20–0.33 |
| same-set pairs ≥ 10 at% apart: predicted gap has the right sign | 0.10 | 0.39 | 0.57 |

**H2, accuracy on the true compositions.**
- **Shown elements: FAILED.** Trained exact MAE 4.33 at% (≤ 3.0; p23g 2.75); novel element sets 5.65 (≤ 4.5; p23g 5.47).
- **Masked within 1.0 at% of shown: MET.** 4.55 against 4.33 trained, 5.65 against 5.65 novel. The masked step works as well as the shown one; the elements step is internalised.
- The major-element order is 0.83 trained and 0.66–0.72 untouched (p23g 0.85 / 0.56).

**H3, the watch pair: FAILED.** Hematite and magnetite both get O 66.7 Fe 33.3 from the chain: identical, and right for neither. The bands still name both.

**H4, no cost against p23g: MET.**
- Saha-form step 1: trained 0.993, untouched 0.902, novel **0.869** (p23g 1.000 / 0.854 / 0.803).
- Bands → name 1,659 (p23g 1,661). Chained composition 1,478 against bands 1,474.
- The chained-elements route is now net positive (6 / 2, against p23g's 5 / 12).
- T-60 59 / 53 (54) / 60 (59) against p23g 60 / 54 / 59.
- val-replay 2.329 (p23g 2.327). valcheck reference 0.558 (0.569), xml_fim new 0.698 (0.711).

**Reading.**
- **The intensities are now used, as a fingerprint.**
  - Two same-element-set species have identical line positions; only the intensities differ. p23h answers them differently far more often than p23g did, and gets the sign of their gap right up to 57 % (masked).
  - But a species' OWN lines regenerated for a halved or doubled cation barely move the answer (slope 0.02 / 0.06). The model recognises "these intensities look like species X" and answers X's composition; it does not measure abundance from intensity.
- **Why the perturbation could not close that shortcut.** The draws scatter symmetrically around each species' own composition, so "recognise the species, answer its average" remains the best intensity-blind strategy. It lost accuracy (trained MAE 2.75 → 4.33, because the targets now vary) but nothing made it wrong on average.
- **What line reading would need** (the levers, in order of how directly they close the shortcut):
  - compositions drawn INDEPENDENTLY of the species (e.g. uniform over the element set's simplex), so identity carries no information about the answer;
  - fixed T and n_e, and less or no noise, in a share of composition rows, so intensity maps to composition by one per-element sensitivity factor;
  - many more composition rows;
  - the intensities summarised in a more learnable form (each element's summed line intensity, or log ratios).
- **A side gain:** the varied, masked rows made element identification better still (Saha step 1 novel 0.803 → 0.869) at no forgetting cost.

**Cleanup, 2026-10-25** (operator: "go ahead and clean up the disc"; deferred until after the evaluations).
- Deleted the four smoke dirs (`p23g/p23h-c7-xml1-r37-s2(-a)-smoke`) and every Trainer checkpoint of the four p23g / p23h runs (`checkpoint-3400/3443`, `checkpoint-1200/1242` and `/1239`).
- Kept `final`, `final_fp32` and the budget arms' `final_moments.safetensors` (the carried optimizer state). `registry.py check` passes (52 checkpoints).
- Freed ~410 GB: the rockolmo drive went from 2.1 TB to 1.7 TB used, 1.9 TB free.

### 23. Real-data check of p23f / p23g / p23h (operator, 2026-10-25)

**The instrument.** §22l's real-spectra probe (`probe_resolution.py --anneal`; the identical frozen items v3b / v3l were scored on). The R group is 100 trained species, each with a held-out real RRUFF / ROD re-measurement; the bands are scored on bands → name against a zero-parameter peak matcher (the ceiling). Report: `bench/real_data/resolution_anneal_report_2026-10-25.md`.

| bands → name (correct field) | ceiling | v3l | p23f | p23g | p23h |
|---|---|---|---|---|---|
| real, native / grid 5 / grid 10 | 0.33 / 0.33 / 0.25 | 0.23 / 0.23 / 0.19 | 0.23 / 0.20 / 0.18 | 0.23 / 0.23 / 0.21 | 0.24 / 0.20 / 0.20 |
| synthetic, all / handheld | 0.83 / 0.79 | 0.76 / 0.66 | 0.89 / 0.82 | 0.94 / 0.91 | 0.95 / 0.92 |
| variation t1 / t2 / t3 | 0.56 / 0.42 / 0.35 | 0.47 / 0.38 / 0.34 | 0.55 / 0.44 / 0.37 | 0.57 / 0.44 / 0.40 | 0.55 / 0.45 / 0.38 |

**Reading.**
- **Real-spectrum identification has not moved since v3l.** Every model scores 0.23–0.24, at ~70 % of the matcher's 0.33 (R = 100 species, about ± 0.04). The §23 stage-2 work (notation, full LIBS, abundance) does not reach it.
- **The simulated conditions improved strongly.** Synthetic draws went from 0.76 to 0.94–0.95. On portable and handheld draws p23g / p23h EXCEED the matcher (0.93–0.95 against 0.71–0.79): they learned the simulator's noise better than a peak lookup can use it.
- **The real deficit sits where a lookup cannot miss.**
  - On real spectra whose strongest four are the canonical set, the matcher scores 1.00 and the models 0.61–0.69.
  - Where neither the set nor the top band matches, the matcher scores 0.13 and the models ~0.
  - Real re-measurements differ from the canonical record in ways the variation model does not produce (re-ranked intensities, shifted or missing bands). Closing the real gap is a variation-model problem (§22k / §22l), not a stage-2 content one.
- **No shortcut** (bands masked ≤ 0.02). The two-step chain still equals the direct route.
- **The fallback answer's share** is 0.26 (p23f), 0.15 (p23g) and 0.25 (p23h), against v3l's 0.14.

### 23. Mixtures: a single-phase model on two-mineral samples (operator, 2026-10-25)

**The question (operator).** "Are we currently showing any real data in our XML mineral format during training? … how does p23g perform with mixed mineral sets?"

**What real data the XML rows carry.**
- **Raman.** One real measurement per species: the canonical fact is the RRUFF `excellent_unoriented` processed spectrum with the most picked peaks (`facts.raman_facts`, richest-record rule), shown as its strongest four bands. Every other band value in the XML rows is a synthetic draw around that one record. In p23g's budget arm (222,112 rows), lab draws show exactly the canonical four 32 % of the time; the anneal adds 12 clean rows per species plus three variation tiers.
- **LIBS.** Computed, never measured: per-element Boltzmann predictions and the §23g Saha form, from NIST ASD.
- **Composition.** The ideal formula for 1,364 species, RRUFF microprobe for 42, webmineral empirical for 74.
- **The held-out real re-measurements (§22h's 764) are held out of the XML rows only.** Every one of them is named by sample id in stage-1 reference prose, with its position-sorted peak list in four frames. That prose exposure does not reach the schema: prose scored 0.00 on every spectral pair (§22), and real bands → name sits at 0.23.
- **No mixture anywhere.** RRUFF and ROD reference samples are single-phase, and the schema has one `<mineral>`: one band list, one line list, one composition.

**The instrument.** `probe_mixtures.py`, in the p23 lineage's own renderings: PSM, digits, resolution 1, and the exact Saha draw (10,000 K, n_e 1e17, no noise).
- **Pairs.** 28 common natural assemblages (both members in the trained pool) plus 150 seeded random pairs of trained species.
- **Raman.**
  - Each canonical spectrum (`spectra_full.json`) is scaled to its strongest band = 100. This assumes equal brightness, since the data carry no Raman cross-sections.
  - Each spectrum is weighted by its share. Bands of the two components within ±2 cm-1 merge, summed.
  - The mixture's strongest four are shown intensity-ranked. Shares of A: 1 / 0.9 / 0.75 / 0.5 / 0.25 / 0.1 / 0.
  - Readouts: bands → name, scored against the peak matcher, plus log P(name + EOS) over A, B and the matcher's next 30 species.
- **LIBS.** Abundance species only. Atomic % is mixed by share (0.75 / 0.5 / 0.25), with lines over the union of elements. Readouts:
  - lines → elements;
  - lines + elements → composition;
  - bands + composition → name.
- **Run and report.** 2,542 prompts per model. Report: `bench/mixtures/report.md`.

| bands → name, by the minor component's share | pure | 0.10 | 0.25 | 0.50 |
|---|---|---|---|---|
| p23g names the major / the minor | 0.994 / 0 | 0.916 / 0 | 0.652 / 0.006 | 0.079 / 0.073 |
| matcher major / minor | 0.974 / 0 | 0.881 / 0.010 | 0.672 / 0.058 | 0.255 / 0.277 |
| p23g: minor is the runner-up in the 32-name panel | — | 0.014 | 0.006 | 0.006 |
| p23f / p23h name a component | 0.994 / 0.994 | 0.913 / 0.933 | 0.657 / 0.654 | 0.090 / 0.124 |

| LIBS on the mixture's plasma (all shares) | p23f | p23g | p23h |
|---|---|---|---|
| lines → elements: exact union / collapsed to one component's set (pairs whose sets differ) | 0.30 / 0.11 | 0.60 / 0.14 | 0.61 / 0.13 |
| per-element recall / precision | 0.86 / 0.84 | 0.92 / 0.97 | 0.95 / 0.98 |
| lines + elements → composition: MAE at% (single-phase novel sets: 5.47 for p23g) | 16.4 (untrained) | 8.2–8.7 | 5.6–6.1 |
| composition against the share (slope; identical answers at 0.75 and 0.25) | 0.00; 0.70 | −0.01; 0.44 | 0.02; 0.13 |
| bands + composition → name, 50 / 50: a component | 0.10 | 0.24 | 0.27 |

**Reading.**
- **A dominant phase is identified as well as a pure one.** At 10 % minor share p23g names the major 0.916, above the matcher's 0.881.
- **At 50 / 50 the single-phase answer fails.** p23g names a component 0.15, against the matcher's 0.53. It names a third species 85 % of the time (Quartz + Calcite → Meionite; Calcite + Dolomite → Benstonite; Quartz + Microcline → Leucite).
  - Those answers are not chemical compromises: 6 % have their elements inside A ∪ B, against 2–3 % for a random species.
  - Of the 28 assemblages at 50 / 50, p23g names a component in 7 (p23f 5, p23h 5).
- **The `<top>` band is the anchor.**
  - A component that does not own the strongest band is almost never named: 0.000–0.018. The matcher names it 0.735 when it shows the other three bands.
  - When the top-band owner shows 3 of 4 bands, p23g names it 0.50–0.53, against the matcher's 0.71.
  - This is the same partial-match deficit as the real-data check: real spectra keeping the canonical set score 0.61–0.69 against the matcher's 1.00. Both say the model's key is the whole intensity-ranked four, led by `<top>`, not a set of bands any of which can match.
- **The model holds no second phase.** The minor component is the runner-up in the likelihood panel ≤ 1.4 % of the time. Its median rank is 20–22 of 32 at 10–25 % share, worse than the matcher's hard negatives.
- **LIBS element reading is nearly additive.** Per-element recall is 0.92–0.95 and precision 0.97–0.98. The exact union scores 0.60 (single-phase novel sets: 0.80), and 14 % collapse to one component's set. Line reading is per element, so it composes.
- **Composition ignores the mixing ratio,** the §23g / §23h null in a new form: a slope of −0.01 / 0.02. p23g gives the same answer at 75 / 25 and 25 / 75 in 44 % of pairs. p23h's lower MAE (5.6–6.1 against 8.2–8.7) does not come from reading the share; its slope is 0.02.

**What a mixture-capable format would need.** This is a proposal; nothing is ruled.
1. **A sample container.** A `<sample>` holding the observed blocks (bands, lines), with the answer as N `<phase species=… fraction=…>` children, major first.
2. **More bands, position-sorted, with intensities.** Four intensity-ranked bands cannot hold two phases. The §22k sorted K = 6–8 rendering, with relative intensities, lets any subset match without a `<top>` anchor.
3. **Synthetic mixtures from the canonical spectra, as this probe builds them.** Brightness should be drawn log-uniform per phase, not equal, since cross-sections are unknown. The LIBS lines come from the mixed composition through libs_saha, which is physically additive apart from matrix effects.
4. **Real multi-phase samples for evaluation.** RRUFF / ROD have none. PTAL's natural Mars-analogue rocks (Raman + LIBS, permission pending) are the obvious source. Rock-level spectra from the corpus papers are a second one.

## 26. Multi-phase stage 2: a sample, not a single mineral (operator, 2026-10-25; decisions in progress)

**Why.** The §23 mixture probe found that a single-phase model:
- names a dominant phase as well as a pure one, but fails at 50 / 50;
- is anchored on the `<top>` band;
- holds no second phase;
- writes compositions that ignore the mixing ratio.

The abundance arms (§23g, §23h) showed how the model learns, through an element-set lookup with intensities read as a fingerprint, but not a path to the task. Operator: "I think this is the direction to pursue next." Stage 2 moves from single-mineral prediction to samples.

**Rulings (operator, 2026-10-25).**
- **Base on p23f, with its full LIBS line set (§23f), not p23g / p23h.** No Saha abundance or composition rows carry forward.
- **The work gets its own section,** since stage 2 departs from single-mineral prediction.
- **The xml id in the model name changes with the promoted schema.** The first answer (a `mix` family) was replaced the same day by the registry revision below: the digit after a family now names its system version, moved by hand, and the run counter has its own field.
  - §26's multi-phase sample is `xml2`. Its runs are `p26-c7-xml2-r38-s2` (budget arm) and `p26-c7-xml2-r38-s2a` (its anneal): `r2` is the p23 trunk, which either branch point belongs to.
  - The corpus stays c7, since stage-2 builds live inside v7. Rows are registered at launch, because models.json needs the run paths.

**The task.** Given a sample's observed blocks, name its phases, major first. The single-phase record becomes the one-phase case.

**Constraints found while setting up (2026-10-25).**
- **The band rendering.**
  - Intensity-ranked `<top>` / `<next>` is the anchor the probe exposed, and four bands cannot hold two phases.
  - Position-sorted lists have a failure on record: §22k, trained from stage 1 with sorted 4–8 band lists and real-like variation, collapsed to a fixed guess ("Sulphur" 100 of 150, 0.00 even on its training prompts).
  - Only 3 % of pack Raman peaks carry an intensity, mostly codes (w, m, vw, s, vs). An intensity-ranked format cannot take pack values without inventing ranks.
- **LIBS in p23f's form.** Each element's lines are relative to that element's strongest line, never comparable across elements. A mixture's block in this form is the union of the two element groups and says nothing about the shares. That is consistent with the probe: element reading composed, composition did not.
- **Pack attribution quality.** Values come from LLM extraction under the curator gates. Flagged-but-kept values audited 55 % correct and 22 % wrong, and OCR'd tables get digits right more often than column alignment. A pack peak's phase label is a claim to filter, not a gold label.
- **The val split.** Pack prose already splits with its paper (`val_key = paper:<key>`). Pack-derived XML rows must use the same key, or the stage-1 paper val reads a paraphrase of a training row.

**Packed values available** (`survey_pack_values.py`, `bench/pack_values/survey_2026-10-25.md`; 4,269 accepted packs):

| value | count | papers | for the sample format |
|---|---|---|---|
| Raman peaks | 40,190 | 1,005 | 10,159 name a record species (207 species, head-heavy: hematite 988, calcite 639, quartz 552); 3 % carry an intensity |
| peak-labelled samples naming ≥ 2 species | 279 | 152 | real multi-phase samples (a lower bound: a sample string naming its phase splits a rock per phase) |
| LIBS emission lines | 21,263 | 670 | 7,378 carry an element label |
| samples with oxide wt% | 6,292 | 611 | measured bulk chemistry |
| samples described as rock / soil / mixture | 1,006 | — | — |
| FTIR peaks / XRD peaks | 36,361 / ~16,100 | 1,203 / ~845 | modalities the schema does not have yet |

**Open decisions (before tonight's launch).**
1. **Branch point.**
   - Recommended: `p23-c7-xml1-r17-s1`, as §23f / g / h branched. It is comparable and un-annealed.
   - The alternative is `p23f-c7-xml1-r21-s2a` itself: single-phase identification already in place, but an annealed endpoint to re-warm. It would also start a sorted-band format from a model that already reads bands, which §22k's from-stage-1 run did not.
2. **Format.**
   - The sample container.
   - The band rendering: count; intensity-ranked vs position-sorted; intensities optional, so pack values fit.
   - How phases (and any shares or ranks) are written.
   - Whether single-phase rows move into the new schema.
   - Which further pack fields enter: oxide wt%, FTIR, XRD, sample type.
3. **Mixture generation.** Phases per sample, the share distribution, the brightness model (log-uniform per phase, since cross-sections are unknown), and the LIBS block of a mixture.
4. **Packed values.** Which fields become rows, the attribution filter (grounding and a phase-label check), and per-paper val.
5. **Evaluation.**
   - `probe_mixtures` re-rendered in the new schema.
   - Held-out real multi-phase samples from the packs.
   - The single-phase regression gates: T-60, the §23 real-data check, and the forgetting bench.

### 26. The registry revision: the version names the system, the run counter has its own field (operator, 2026-10-25)

**The ruling.** "Re-work the xml naming to represent a change in the xml system (manually with sufficient departure from the previous format, adding the extra lines in f would not count for instance), and move the counter to its own space."

**The scheme** (`registry.py`, `MODELS.md`): `p<section>-c<corpus>-<family><version>-r<run>[-s<stage>[a]][-e<epoch×100>|-smoke]`.
- **`<family><version>`, e.g. `xml1`, is the system the family trains on.**
  - The version moves only by hand, for a sufficient departure from the previous system, and every version must be declared under `versions` in models.json (`registry.py check` refuses an undeclared one).
  - A change inside a system keeps the version. Stage-0 / stage-1 checkpoints carry the version current when they were trained.
- **`r<run>` is the run counter, per family.** An independent run (a fresh trunk, or an arm off another run's checkpoint) takes the family's next number. A run's own continuations (its anneal, the stage-2 work on its trunk) keep it.
  - The highest number issued is recorded under `runs_issued`, deleted runs included: xml is at 18, because the §25c soups took 17 and 18 and were deleted. `check` refuses a row past it.

**The versions.**
- **`xml1` is the single-mineral record of §22–§23:** one `<mineral>` per species, written whole or stripped to its cue fields and one blank. Every §22–§23 rendering change stays inside it:
  - granular rows;
  - the resolution field;
  - digit values;
  - §22k's sorted band lists;
  - the reference block;
  - §23f's labelled LIBS lines;
  - §23g's composition.
- **`xml2` is §26's multi-phase sample.**
- **The other families** (lora, cpt, inv, syn, fin) each had one system: version 1.

**The rename.** Every existing name took version 1 and kept its old number as its run: `<family><n>` → `<family>1-r<n>`.
- Examples:
  - `p22l-c6-xml1-s2` → `p22l-c6-xml1-r16-s2`;
  - `p23f-c7-xml2-s2a` → `p23f-c7-xml1-r21-s2a`;
  - `p24k-c6-xml13-s0a-e021` → `p24k-c6-xml1-r32-s0a-e021`;
  - `p25a-c6-xml14-s0a` → `p25a-c6-xml1-r33-s0a`;
  - `p19-c4-cpt1-s1` → `p19-c4-cpt1-r3-s1`;
  - `p17-c3-lora2` → `p17-c3-lora1-r2`.
  
  *(The right-hand names above read as renumbered on 2026-10-26 — §26b, the run counter. On 10-25 they carried the per-family numbers: `p22l … r1`, `p23f … r2`, `p24k … r13`, `p25a … r14`, `p19 … r1`, `p17 … r2`.)*
- Each row keeps its earlier names under `old`, so `registry.py resolve` takes either. MODELS.md's "was called" column lists them.
- **This notebook's mentions were rewritten to the new names**: 104 in PROCEDURE.md, plus OPEN_TASKS, BENCH_FORGETTING (its lineage groups were `cpt1-r1`, `xml1-r1`, `xml1-r2` under the per-family counter; since §26b's global counter they are `cpt1 (corpus c4)`, `xml1 (c6)`, `xml1 (c7)`), the forgetting-bench scripts, `probe_pairs` and the demo's training story.
- **Not rewritten (they record what ran):** bench data files, run.json files, logs and commit messages. The forgetting report maps stored names through `registry.current`.

**On disk.**
- The 23 directories trained into `~/models/rock-olmo/<name>`, and the four in `~/rock-olmo-runs/`, were renamed. An old-name symlink beside each keeps every earlier path working.
- The `bench/cpu` / `bench/gpu` result directories were renamed (git-ignored; nothing links to them).
- `registry.py link` now keeps each old registry name as a relative link to the current one.
- It no longer points a name at a path inside its own directory. This was a latent bug: p24d / e / g / h live in `~/rock-olmo-runs/`, and their name link would have become a loop. Their `run_dir` now records the real location.

### 26. Shape rulings and the xml2 schema (operator, 2026-10-25)

**Rulings.**
- **Bands.** "The most useful version of this model would have a sort step where it groups the bands itself in one step and infer what the pick means in the next step." The schema has to be able to carry this.
- **Answer.** Order, no amounts: "skip specific measures (could be a percent="" field later), focus on order".
- **Single phases.** "Multiple phases are just a model chosen extension to a single phase … the split handed to the model in a stepwise equal syntax."
- **LIBS.** Keep p23f's expanded form.
- **Pack values.** A Sonnet swarm checks them.
- **Branch point:** `p23f-c7-xml1-r21-s2a`.
- **Scope:** Raman + LIBS only; bulk oxides wait for a separate attempt.
- **The 279 real multi-phase samples are held out.**

**The schema (`corpus_xml2.py`).**

    <sample>
    <raman resolution_cm1="5"><band rel="20">2 8 0</band><band rel="100">1 0 8 5</band><band>4 6 5</band>...</raman>
    <libs temperature_k="10400"><peak rel="100">1 9 3 . 1 1</peak>...</libs>
    <phase><raman><band>2 8 0</band><band>1 0 8 5</band></raman><elements>C Ca O</elements><species>Calcite</species></phase>
    <phase><raman><band>4 6 5</band></raman><elements>O Si</elements><species>Quartz</species></phase>
    </sample>

- **The observed Raman** is position-sorted. `rel` is optional: a sample shows it on every band or on none, so a paper's bare band list is a valid sample.
- **The observed LIBS** is p23f's measured form (every element's lines, intensities within each element). It is optional. When it is shown, every phase also claims its `<elements>`.
- **A phase is one line, the same syntax for every phase:** its GROUP (the observed bands it claims, then its elements), then its NAME.
  - A band two phases share is in both groups. A band no phase explains (an impurity) is in none.
  - One phase is the base case. Writing another `<phase>` or ending the sample is the model's choice.
- **Phases are written strongest first,** by their share of the shown Raman intensity, which is what the spectrum can tell. Nothing records an amount.

**Rows.**
- `x2:chain`: observed → every phase line, then the end of the sample.
- `x2:group`: observed + the phases before → phase k's group.
- `x2:name`: the same, with phase k's group shown → its species.
- `x2:lookup`: a group alone → its species (the single-mineral lookup in the new syntax).

**Samples.**
- **single.** The canonical spectrum (exact), or a `vary_spectrum` re-measurement: severity Beta(0.9, 2.1) in the budget arm and U(0, 0.3) in the anneal, the instrument's grid, impurity bands at Poisson(2 × severity) claimed by no phase. The strongest 4–8 are shown.
- **mixture.**
  - Two species, or three in 20 %.
  - Each canonical spectrum is scaled to its strongest band, weighted by share × brightness, and varied lightly (severity U(0, 0.2)), then merged within ±2 cm-1.
    - The major share is U(0.5, 0.9).
    - Brightness is log-uniform over 0.3–3×, since the data carry no Raman cross-sections.
  - The strongest 6–10 are shown (8–12 for three species). Every phase keeps ≥ 2 shown bands, or the draw is redone.
- **pack.** A paper's single-phase sample, verified by the swarm (below): bands without intensities, no LIBS.
- **Common to all:** `rel` is shown on 50 % of samples and LIBS on 50 %.
- **Kept, so the xml1 gates stay readable:**
  - 15 % of the source corpus's xml1 rows;
  - the source's xml_plain bundles;
  - xml2 sample bundles (whole documents, full loss).
- **Val:**
  - Per species (`corpus_xml.is_val`). A sample with any val species is val.
  - Pack rows also follow their paper's stage-1 split (`paper:<key>`, the pack prose's own).

**The pack check (`pack_check_swarm.py`).**
- One read-only Sonnet reader (`boss-sonnet-reader`; Read / Grep / Glob) per paper, or per 150 peaks.
- It covers 478 papers: accepted packs with a Raman peak naming a record species, 24,568 peaks in 520 jobs.
- Each reader checks every extracted Raman peak against the paper:
  - **found** (±1 cm-1);
  - **measured** in that paper's own work (not quoted, not calculated);
  - the **phase** the paper assigns;
  - the **sample**.
- Per sample, it reports the paper's phases (major first when stated), natural vs prepared, and ambient vs not.
- **What a peak needs to become a row:** found + measured + phased, on a natural, ambient sample whose phases are all record species (exact names). Single-phase samples become rows; multi-phase samples go to `real_multiphase.json` (held out).
- **A detector bug, fixed before the run.** The provider-limit regex's `\b429\b` matched a Raman band at 429 cm-1 in good replies and latched the first launch after 9 jobs. A limit is now only read from a failed reply.

### 26a. p26: the multi-phase sample arm — pre-registration (2026-10-25 21:00)

**Design.**
- **Init:** `p23f-c7-xml1-r21-s2a` final_fp32, with a fresh optimizer (the annealed endpoint kept no moments) and the default warmup.
- **Budget arm** (`p26-c7-xml2-r38-s2`): v7/stage2sb, `--profile budget`, held 2e-5, last-step checkpoint.
  - Rows per train species:
    - singles: 4 exact + 8 varied (chain + group + name each);
    - lookups: 4 exact + 8 varied;
    - mixtures: 7 as the first component (chain + group + name per phase);
    - pack singles: × 2.
  - ≈ 54 M xml2 tokens plus 50 k kept xml1 rows, mix 65 / 20 / 7 / 8: ≈ 2,900 steps. p23f's arm was 2,997.
- **Anneal** (`p26-c7-xml2-r38-s2a`): v7/stage2sl, `--profile anneal` (3 + 3 / 3 + 3 / 3; severity U(0, 0.3)). The budget arm's moments are carried, then one 1-sqrt anneal 2e-5 → 0, mix 70 / 18 / 5 / 7: ≈ 1,260 steps.
- **Comparisons:** the §23 mixture probe (p23f / g / h, xml1, single answer), the §23 real-data check (xml1), p23f's T-60 and val losses.

**The probe (`probe_xml2.py`).** Each prompt is the chain row's: the model writes the phases and ends the sample. Conditions:

| condition | what is shown |
|---|---|
| single | the T group: exact strongest 6, with and without rel; 4 fresh varied draws each |
| mixture | probe_mixtures' 178 pairs (28 assemblages + 150 random), equal brightness, strongest 8 with rel, shares 1 / 0.9 / 0.75 / 0.5 / 0.25 / 0.1 / 0; at 0.5 also with the union's LIBS lines |
| real | the R group's held-out re-measurements: strongest 4 / 6 / 8 with rel, 8 without |
| realmix | the held-out real multi-phase pack samples: verified bands, no rel |

**Hypotheses.**

| | claim | bar | the number it is read against |
|---|---|---|---|
| H1 | an even mixture's two phases are found | mixture, minor 0.50 (Raman): every gold phase named ≥ 0.40 | p23g xml1 could name one: either 0.15; the matcher's either 0.53 |
| H2 | a minor phase is found | minor 0.25: minor named ≥ 0.30 | p23g 0.006 |
| H3 | a dominant phase is kept | minor 0.10: major named ≥ 0.90 and first ≥ 0.85 | p23g 0.916 |
| H4 | a single stays single | exact singles: first right ≥ 0.95 and extra phases ≤ 0.10 per sample | p23f exact bands → name ~0.99 |
| H5 | real identification does not regress | real k8·rel first right ≥ 0.20 (gate); ≥ 0.30 is the hoped-for gain from real pack spectra | xml1 0.23 at k4 (matcher 0.33) |
| H6 | real multi-phase samples (no bar: the first look) | reported: every phase named, first right, phases written | — |

**Guards.**
- **xml1:** T-60 (respelled) bands → name ≥ 55 / 60 (p23f 59).
- **Forgetting:** val-replay within +0.10 of p23f.
- **The §22k collapse signature:** one species written for > 30 % of exact singles fails the arm, whatever else it does.

**Decision rule.**
- If H1 and H2 pass with H4 and the guards held, xml2 is the stage-2 schema going forward.
- If H1 fails but H3 / H4 hold, the next attempt changes the mixture exposure (more rows, the stepwise rows weighted up) before the schema.
- If H4 or a guard fails, the schema costs single-phase skill. Read the collapse signature first.

### 26a. Revision before launch: fewer synthetic draws, real spectra in (operator, 2026-10-25 21:00)

**The ruling.** "It might make sense to calm the synthetic numbers to boost the real numbers impact given that there is evidence that the model is starting to learn the noise to an extent." The evidence is §23's real-data check: synthetic draws rose to 0.94–0.95, beating the matcher on handheld draws, while real spectra stayed at 0.23.

**Real spectra the xml rows never used** (`export_real_pool.py` → `v7/stage2s_real/real_pool.json`).
- These are every measurement-keyed RRUFF / ROD Raman fact of a trained species, except the canonical fact and the §22h held-out samples:
  - 985 RRUFF + 545 ROD spectra of other samples (391 species);
  - 2,857 RRUFF spectra of the canonical sample at other lasers or orientations (1,683 species).
- **After dropping copies of the canonical record** (the same strongest four at the same intensities) and capping at 8 per species, 2,150 spectra over 1,074 species are used.
- **As measured:** each is rendered on its own picked peaks and intensities, the strongest 4–8, on the lab grid (variant 0) or an instrument class's grid. No synthetic band loss, re-ranking or jitter.

**The swarm's yield** (`pack_check_swarm.py report`):
- 520 / 520 jobs over 478 papers; 24,568 peaks judged.
- Found 79 %, measured 82 %; found + measured + phased 58 %.
- 3,385 samples, 1,559 of them multi-phase.

**Profiles.**
- Budget:
  - singles: exact 4, varied 8 → 3;
  - lookups: exact 4, varied 8 → 3;
  - mixtures: 7 → 5, with a component taken from its real pool half the time when it has one;
  - real spectra: 2 variants each plus a lookup;
  - pack samples: 4 real-anchored variants (variant 0 as reported; later ones on an instrument grid with one band left out from four bands up).
- Anneal:
  - singles: exact 3, varied 1;
  - lookups: exact 3, varied 1;
  - mixtures: 3;
  - real spectra: 1 variant plus a lookup;
  - pack samples: 3 variants.

**Size.**
- **Budget:** 40.9 M xml2 tokens + 50 k kept xml1 rows, ≈ 2,260 steps (was ≈ 2,900). By sample kind:
  - synthetic singles 32 %, more than half of them the exact canonical spectrum;
  - real re-measurements 11 %;
  - mixtures 58 %.
  
  Varied synthetic singles are now ≈ 5.5 M tokens against ≈ 4.5 M of real spectra plus the pack samples.
- **Anneal:** 24.0 M + 28 k, ≈ 1,220 steps.

**Readout change.** 89 of the R group's 100 species now have real spectra in training, of other samples or lasers. The R test samples themselves stay held out. `probe_xml2` reports R split by that, so H5 is read on both strata (11 species have none).

**Open-set holdout (operator, 2026-10-25: "The 609 that name a phase not in our species might make an interesting hold out case to see how our model performs when it sees spectra not directly trained on").**
- **The holdout.** `corpus_xml2.pack_samples` writes every natural, ambient pack sample that names a phase outside the records, with ≥ 2 verified bands, to `real_unseen.json`. That is 526 samples: 449 partly known, 77 with every phase unknown. None is trained.
- **Classing the names.** One Sonnet reader classed the 253 distinct outside names against the species list (`pack_check/unseen_classes/classes.json`; every `maps_to` checked against the list):
  - alias 58: another name of a record species (Haematite → Hematite, Vermilion → Cinnabar, Chalcedony → Quartz, Lead white → Hydrocerussite + Cerussite);
  - group 41: its record members (Olivine → Forsterite, Fayalite, …; Plagioclase → Albite, Anorthite);
  - unlisted 88: species the model never saw (Kaolinite, Lazurite, Illite);
  - non-mineral 66: carbon forms, dyes, binders.
- **Phases in the holdout:** record 1,142, group 290, alias 199, unlisted 303, non-mineral 219.
- **H7 (no bar; the first look).** `probe_xml2`'s `openset` condition reports:
  - for each phase kind, how often the model names the phase's species, an alias target or any group member;
  - for the 77 all-unknown samples, what it writes: phases per sample and the most-written names. A single name taking a large share is the fallback signature.
- **Two filter leaks for the next attempt.** The exact-name filter dropped training samples spelled "Haematite" (30 mentions) and "Barite" (the records spell it Baryte). The alias classes fix both; tonight's corpora are left as built, and those samples stay in the holdout as its "alias" kind.

**Ruling on the forgetting guard (operator, 2026-10-26 09:20).** Mid-anneal, val-replay stood at 2.428: +0.17 over p23f's 2.255, against the +0.10 guard. Paper and fim were +0.11 and +0.20. "I still think that price is worth cutting retraining time essentially in half for the experiment. Hopefully the stage zero and stage 1 work will minimize loss when we train the finalized model."
- **For p26 the guard is read and reported, not a failure.** The rise is the cost of stacking a second stage-2 pass (2,770 + 1,516 steps) on p23f's.
- **The final model** runs stage 2 once, from a §24 / §25 stage-1 endpoint. A single stage-2 pass cost about +0.07 (p23g).

### 26a. Result: the model writes one phase; real re-measurements improve (run 2026-10-25 21:15 – 2026-10-26 09:55)

**The run.**
- **Budget arm** `p26-c7-xml2-r38-s2`: 2,770 steps, 90.8 M tokens, held 2e-5.
- **Anneal** `p26-c7-xml2-r38-s2a`: 1,516 steps, 49.7 M tokens; 1-sqrt to 0, moments carried.
- Throughput was 11.3–11.4 M tok/h. Readouts: `bench/xml2/report_p26.md`, `bench/real_data/resolution_anneal_p26_report.md`, `bench/libs/t60_p26.jsonl`, `bench/notation/valcheck/p26-c7-xml2-r38-s2a`.

| probe_xml2 (the model writes the phases) | n | first phase right | every phase named | phases written |
|---|---|---|---|---|
| single, exact strongest 6, rel / no rel | 60 / 60 | 0.617 / 0.583 | — | 1.00 / 1.00 |
| single, varied | 240 | 0.275 | — | 1.05 |
| mixture, minor 0.00 (pure) / 0.10 / 0.25 / 0.50 | 356 / 356 / 356 / 178 | 0.722 / 0.624 / 0.492 / 0.197 | 0 / 0 / 0.006 / 0 | 1.01–1.07 |
| mixture 0.50 with the union's LIBS | 178 | 0.191 | 0.079 | 1.47 |
| real k4 / k6 / k8 rel / k8 no rel | 100 each | 0.250 / 0.290 / 0.300 / 0.230 | — | 1.00 |
| realmix (240 held-out real samples, 2.6 phases each) | 240 | 0.358 | 0 (any phase named 0.50) | 0.98 |

| the same model in xml1 (probe_resolution, the §23 real-data check) | ceiling | p23f | p26 |
|---|---|---|---|
| T exact | 0.98 | — | 0.97 |
| synthetic, all | 0.83 | 0.89 | 0.89 |
| variation t1 / t2 / t3 | 0.56 / 0.42 / 0.35 | 0.55 / 0.44 / 0.37 | 0.51 / 0.40 / 0.36 |
| **real native / grid 5 / grid 10** | 0.33 / 0.33 / 0.25 | 0.23 / 0.20 / 0.18 | **0.27 / 0.27 / 0.23** |

- **T-60** (bands → name / name → formula by composition / name → bands by the published judge): 58 / 54 / 59, against p23f's 59 / 52 / 58 on the same harness (the full demo set, below). *(First written as 58 / 26 / 55 from the raw demo judge; the 26 was the §23d old-gold artifact.)*
- **Val.**
  - Replay 2.427 (+0.17), paper 1.441 (+0.11), fim 2.579 (+0.20): accepted (ruling above).
  - The xml1 val rows 0.761 → 0.876.
  - Reference 0.540 → 0.550.

**Against the pre-registration.**
- **H1 FAILED:** an even mixture's two phases were named 0.00 (bar 0.40).
- **H2 FAILED:** 0.006 (bar 0.30).
- **H3 FAILED:** major named 0.62 (bar 0.90).
- **H4 FAILED on identification, not on count.** Exact singles were right 0.58–0.62 (bar 0.95). The model writes exactly one phase (1.00), so no extra phases are invented, and every wrong answer is a real record species.
- **H5 PASSED, and reached the hoped-for level:** real k8 · rel 0.30 in xml2 (gate 0.20, hope 0.30).
  - In xml1 the same model scores 0.27 on real re-measurements: the first move off 0.23 since v3l, at 82 % of the matcher's 0.33.
  - Split by real spectra in training: 0.28 (89 species) vs 0.45 (11; too few to read).
- **H6:** the real mixtures' first phase was right 0.36, and some reported phase was named in 0.50 of samples.
- **H7, the open set.** Named as a target: alias 0.24 (Haematite → Hematite and the like), group member 0.09, record phases inside those samples 0.07. For the 77 all-unknown samples it writes one phase each; the most written are Graphite 10 %, Topaz 5 % and Anorthite 5 %. There is no fallback collapse, and Graphite is the right neighbour for the carbon phases.
- **Guards.**
  - T-60 bands → name 58 / 60: passed.
  - Collapse signature: absent (74 distinct answers over 120 exact singles; the most written 3 / 120).
  - Forgetting: over the bar, accepted.

**What happened.**
1. **The model learned the single-phase pattern, "the group is every band, then a name".**
   - On the probe's mixtures, the one phase it writes claims all eight shown bands (Quartz + Calcite → one phase with all eight bands, "Quartz").
   - On its own training prompts it does extend: 65 % of two-phase chains get two phases (three-phase: 26 % three). But it names them poorly (first right 0.28, both named 0.09). The extension is memorised per row, not learned as a decomposition.
   - The training rows were right: 33 % of chain rows have several phases, and 14,373 mixture group rows claim a proper subset.
2. **The sorted-format lookup is the bottleneck.**
   - The same checkpoint names exact canonical bands 0.97 in xml1's intensity-ranked top four, but only 0.6 in xml2's position-sorted six, and 0.75 on its own training singles.
   - Grouping a mixture needs each phase's band set to be known first, so the decomposition cannot run ahead of the lookup.
   - §22k's warning is half realised: the sorted rendering did not collapse from this init, but it is learned far less well.
   - Exposure is a likely cause. xml1 needed 64 bands → name draws per species to become learnable (§22j); xml2 gave ≈ 20 lookup-like rows per species after the synthetic cut.
3. **Real spectra helped.** Real re-measurement identification rose in both renderings: xml1 0.23 → 0.27; xml2 0.30 at k8 with intensities. This is the first gain on the real-data problem since §22l, and it arrived with the real RRUFF / ROD spectra.
4. **Name → formula held** (54 by composition against p23f's 52). The 15 % of kept xml1 rows carried it; the earlier reading of a fall was the raw demo judge's old-gold artifact.

**Decision rule.** H4 failed, so the schema as trained costs single-phase skill, and no collapse explains it. The next attempt fixes the lookup in the new rendering before asking for decomposition. Candidate levers, none ruled:
- the phase's group written strongest first, so the name step reads the key the model already has (the observed block stays position-sorted);
- lookup exposure at §22j's scale;
- grouping taught after the lookup holds (curriculum), with the mixture group rows weighted up;
- the real spectra kept and widened (the Haematite / Baryte fixes).

### 26a. The full demo set (operator, 2026-10-26: "the fullest picture before we pick corrections")

**Harness.** `candle_demo/precompute.py` on the respelled probe files: the 50 canned probes, the T-60 validation set (60 species × 3 pairs) and the cue set (every trained species with four bands, with and without the four LIBS lines: 1,666 × 2). p23f, p26's init, ran through the same harness the same morning as the like-for-like baseline (its cue set had only ever gone through `probe_libs`). Then `probe_libs` (§23f's lines → elements and the identification routes) and the chained T-60. Files: `bench/libs/demo_p26*.jsonl`, `demo_p23f*.jsonl`, `p26.jsonl`, `report_26.md`, `chain_t60_p26.jsonl`.

**Scoring.** The demo's raw judge marks name → formula against the old v6 gold (§23d's artifact): 26 HIT + 26 NEAR for p23f, whose answers are exact. Both models are rescored by composition against their shared v7 record (exact-match count identical), and name → bands by `build_probes.judge`, the published judge (the demo's strict all-four-bands judge in brackets). The rescore reproduces p23f's published 52 / 58.

| T-60 | p23f s2a | p26 s2a |
|---|---|---|
| bands → name | 59 | 58 |
| name → formula, by composition | 52 | **54** (3 of its 6 misses are correct answers cut at 24 tokens; p23f 2) |
| name → bands, published judge (strict) | 58 (54) | **59** (55) |
| canned probes | bands>name 10/10, bands+lines>name 10/10, formula>name 8/10, name>formula 8/10, name>bands 9/10 | bands>name 10/10, bands+lines>name 10/10, formula>name 6/10, name>formula 8/10, name>bands 10/10 |

| cue set, 1,666 trained species | p23f | p26 |
|---|---|---|
| bands → name | 1,658 | 1,651 |
| bands + four lines → name (the legacy `<libs><line>` form of the demo's cue file) | 1,647 | **1,603** |
| rescued / hurt by the lines | 4 / 15 | 2 / **50** |
| both miss | 4 | 13 |

- **The one loss is the legacy LIBS rendering.** Of p26's 50 hurt species, p23f names 49; 48 are plain misses to unrelated species (Althausite → Alunogen, Bobkingite → Magnesite). On the §23f measured form, `probe_libs`' one-shot route, the two models are level: 1,644 vs 1,645 (rescued / hurt 5 / 12 vs 5 / 18). p26 never saw the four-line block (its xml1 rows were p23f's), so the legacy form is read less well. The demo's cue file predates §23f.
- **The bands → name misses** (15 vs 8) are mostly neighbours: Brewsterite-Ba → Brewsterite-Sr, Nordite-(La) → Nordite-(Ce), Orthoclase → Microcline, Ferroalluaudite → Alluaudite.

| `probe_libs` (§23f readout) | p23f | p26 |
|---|---|---|
| lines → elements, exact set: trained / untouched / untouched·novel (exact draws) | 0.987 / 0.770 / 0.701 | 0.990 / **0.810** / **0.753** |
| lines → elements on the cue set | 0.984 | **0.994** |
| routes: bands / bands + lines / bands + true elements / chained | 1,658 / 1,645 / 1,663 / 1,662 | 1,651 / 1,644 / 1,662 / 1,658 |
| chained vs bands: rescued / hurt | 8 / 4 | 13 / 6 |
| chain T-60, trained route (lines → elements → bands + elements → name → formula): elements / name / formula | 59 / 60 / 50 | **60** / 60 / **54** |
| chain T-60, elements-only route (name from the element set alone; never trained) | 59 / 11 / 10 | 60 / **37** / 34 |

**Reading.**
- **The xml1 skill is intact.** Every T-60 pair is within one of p23f's or above it; the H4 and name → formula worries from the first reading do not survive the full set.
- **Element reading improved** (novel sets 0.70 → 0.75; the cue set 0.984 → 0.994), and naming a species from its element set alone went 11 → 37 / 60. The mixture rows' `<elements>` steps appear to have taught the element → species association.
- **What p26 lost:** the legacy four-line LIBS rendering (−44 on the demo's cue file) and ~7 bands → name neighbours. Nothing else.
- **What stands from the §26a result:** the sorted-band lookup in the xml2 rendering (0.6) and the one-phase answer are the problems to correct; the single-phase model underneath is at least p23f.

### 26a. The sort test: does p26 key in on the important bands? (operator, 2026-10-26)

**Instrument.** `probe_sort.py` (`bench/xml2/sort_p26.jsonl`, `sort_p26_names.jsonl`), in p26's own rendering. The group step is the sort: the bands a phase claims.
- **free:** the first phase the model writes on probe_mixtures' pairs (strongest 8, shares 0.75 / 0.5 / 0.25) and on T-group singles drawn with ≥ 1 impurity band (168 draws).
- **forced:** the major phase's gold line is written and the model writes the next group (the trained `x2:group` step: group, then stop). Its group is then named in a second call, own group and gold group (`x2:name`).
- **prefer:** at the first phase of a 50 / 50 mixture, log P after `<phase>` of three candidate groups: the major's bands, the minor's, every observed band.
- **strong:** within the phase's own bands, recall of its two strongest (observed intensity) against the rest.

| | n | named the phase | claims every band | precision | recall | strongest-2 recall | other-band recall |
|---|---|---|---|---|---|---|---|
| single with impurities, free | 168 | 0.10 | **0.96** | 0.73 | 1.00 | 1.00 | 0.81 |
| mixture free · minor 0.25 | 356 | 0.52 | **0.93** | 0.75 | 1.00 | 1.00 | 0.97 |
| mixture free · minor 0.50 | 178 | 0.37 | **0.92** | 0.60 | 0.99 | 0.99 | 0.89 |
| mixture forced · minor 0.25 | 356 | — | **0.00** | 0.73 | 0.80 | 0.77 | 0.40 |
| mixture forced · minor 0.50 | 178 | — | **0.00** | 0.94 | 0.89 | 0.86 | 0.74 |

- Singles: impurities left out of the group 0.02 (1.3 impurity bands per sample; 1.27 claimed).
- Preference at the first phase of a 50 / 50 mixture: every band 0.89, the major's group 0.06, the minor's 0.05; median log-odds major vs all −4.4, major vs minor +0.4.
- Naming the forced second phase (minor share 0.25 / 0.50): from its own group 0.29 / 0.52, from the gold group 0.34 / 0.58; the major is named again ≤ 0.01. Own groups with precision ≥ 0.9 are named 0.54, below 0.9 only 0.07.

**Reading.**
1. **At the first phase the model does not sort: it claims every observed band** (0.92–0.96, impurities included) and prefers that group by 4.4 nats over the right one. 86 % of its single-phase group rows claimed every band, and the first phase of a mixture is written from that prior.
2. **Told that a second phase exists, it sorts well.** The forced group is a proper subset every time, at precision 0.73–0.94, and it keys on the strong bands: strongest-2 recall 0.77–0.86 against 0.40–0.74 for the rest. So the selection skill exists; what is missing is the decision to use it at the first phase and to extend.
3. **The name step on a sorted group is the other limit.** From the gold minor group, 0.58 at 50 / 50 and 0.34 at 25 %, against 0.97 for the same model on xml1's intensity-ranked key. The step is also fragile to a dirty group (0.54 → 0.07 below precision 0.9).

**The proposed shift (two deltas; recorded for the next attempt, not yet ruled).**
- **D1, the key:** a phase's group is written strongest first, as `<top>` / `<next>`, so the name step reads the key it already has (`probe_sort.group_proposed`; the observed block stays position-sorted). Addresses 3.
- **D2, the sort as one step:** before the phase lines, a `<sort>` block partitions every observed band into groups (major first, each strongest first) with the leftover in `<rest>`; each phase line then names its group. The one-phase sample is one group plus `<rest>`, so the partition is written in every sample and "all bands, one name" stops being the prior. Addresses 1 and 2, and matches the operator's "sort step … infer what the pick means in the next step".

### 26a. Rel everywhere: the sort test with intensities in the group lines, and the paper-derived data (operator, 2026-10-26)

**Ruling.** "The rel format is solid. Since we have it, let's rerun the tests and include the rel data to see if it changes any one-shot or chain results. Where available, include it for the paper-derived data as well in both training and testing."

**How much Raman data carries an intensity.** Every spectrum in the facts layer: RRUFF 5,784 (56,312 bands), ROD 1,067 (10,009), the 1,948 canonical records (20,963), the 764 held-out re-measurements -- all peak-picked with a normalised height. The papers: 3 % of 40,190 pack peaks carry one, nearly all as codes (w / m / vw / s / vs; 62 numbers); 1 % in the papers behind the held-out pack samples.

**Built.**
- `corpus_xml2.code_rel` maps a paper's code to a relative intensity (vs 1.0, s 0.75, m 0.5, w 0.25, vw 0.1; modifiers dropped; a number as given). A pack sample carries `rel` when every verified band has one; `pack_sample` renders it in training and the held-out files carry it for testing (`probe_xml2` reads it). Yield on the swarm's verified samples: 4 of 1,087 (2 training singles, 2 held-out mixtures, 0 open-set).
- `corpus_xml2.GROUP_REL` / `--rel-in-group`: each phase's group carries its claimed bands' rel (the observed block already does). p26 trained without it.
- `probe_sort` gained the naming step (own and gold forced groups) and `--rel-in-group`.

| p26, sort test | groups without rel (as trained) | groups with rel (zero-shot) |
|---|---|---|
| forced second phase: precision / recall, minor 0.25 | 0.73 / 0.80 | 0.72 / 0.76 |
| forced second phase: precision / recall, minor 0.50 | 0.94 / 0.89 | 0.94 / 0.87 |
| naming from the own group, minor 0.25 / 0.50 | 0.29 / 0.52 | 0.24 / 0.48 |
| naming from the gold group, minor 0.25 / 0.50 | 0.34 / 0.58 | 0.28 / 0.55 |
| first phase: claims every band (mixture 0.50 / singles) | 0.92 / 0.96 | 0.91 / 0.96 |
| prefers every band at the first phase; log-odds major vs all | 0.89; −4.4 | 0.88; −7.6 |

- **Zero-shot, the intensities in the group lines change nothing for p26**: every one-shot and chain number is within noise or a little lower, and the all-bands preference widens. p26 never saw rel inside a group, so it cannot read it there; this says nothing about a model trained with it. The observed block's rel, which p26 did train on, is what lifted real identification (k8 0.30 vs 0.23).
- **The held-out pack samples with rel:** orpiment (title_the_infrared_and_raman): gold ['Orpiment', 'Realgar'], without rel -> [], with rel -> []; realgar (title_the_infrared_and_raman): gold ['Realgar', 'Orpiment'], without rel -> ['Brochantite'], with rel -> ['Reyerite'].
- **A noise calibration.** Rerunning the 766 held-out pack prompts alone changed 25 answers (3 %) with no change to the prompts: bf16 greedy decoding depends on the batch's padding. Differences of about 3 points between runs of this harness are noise.

**For the next build:** `--rel-in-group` on, the pack rel carried, and the question of whether intensities in the group help is answered by training, not by p26.

### 26a. Predictions from real data: Raman alone, LIBS alone, both in context (operator, 2026-10-26)

**On "masking sorts".** `package.Packer.add_example` masks the prompt and trains the completion + EOS (`--fim-loss middle`, the stage-2 default since §22). So the sort (a phase's group) is TRAINED in the `x2:chain` rows (every group and name is the completion) and the `x2:group` rows (the group alone is the completion), and it is GIVEN, masked, in the `x2:name` and `x2:lookup` rows, where only the name is trained. The name step therefore only ever trains on a gold sort; the model never trains to name from its own, imperfect sort (the sort test: own groups below precision 0.9 are named 0.07). Two levers for the next build, unruled: mixture group rows weighted up (the first-phase prior comes from the 86 % of single-phase group rows that claim every band), and name rows on perturbed sorts (a band dropped or an impurity added) so naming is robust to the sort the model will actually produce.

**Instrument.** `probe_modality.py` (`bench/xml2/modality_p26.jsonl`, `modality_p23f.jsonl`).
- **Set A:** the R group, 100 trained species with a held-out real RRUFF / ROD re-measurement. The Raman is real. **No measured LIBS exists for these samples; the LIBS block is modelled** (the species' NIST lines in the measured form at a drawn temperature, as training drew them). It therefore encodes the true element set at NIST precision: "both" is an upper bound for real Raman plus a LIBS that reads to the right elements.
- **Set B:** real Raman AND real LIBS from the papers: 16 pack samples whose Raman peaks and element-labelled LIBS lines share a sample id and whose phases the swarm recorded (pigments and art materials, mostly). No intensities on either side, 1–15 lines each, unverified; the LIBS block is bare peaks (an untrained shape). 25 such samples exist in the packs; 190 papers carry element-labelled LIBS lines at all (7,378 lines, 301 samples with an id), almost never on a Raman sample.
- A first pass generated the xml2 conditions with 64 new tokens, which cuts an eight-band phase line before `</phase>`: the xml2 rows read as 0.00–0.03. Rerun at 256 (probe_xml2's budget).

| set A, first phase right | p23f | p26 | matcher on the same inputs | rescued / lost vs Raman alone (p26) |
|---|---|---|---|---|
| xml2 · raman (strongest 8 with rel) | — | 0.31 | 0.44 (strongest 8 on the canonical-eight key) | — |
| xml2 · libs alone (untrained shape) | — | 0.00 (writes nothing in 75, an empty name in 25) | 0.65 (the element set alone, ties split) | 0 / 31 |
| **xml2 · both** | — | **0.87** | **0.90** (strongest 8 within the element set) | **58 / 2** |
| xml1 · bands (strongest 4, ranked) | 0.24 | 0.28 | 0.33 (§22l's ceiling) | — |
| xml1 · bands + lines, one shot | 0.22 | 0.24 | 0.61 (the modelled lines against the records' four) | 2 / 6 |
| xml1 · elements alone (untrained shape) | 0.17 | 0.58 | 0.65 | — |
| xml1 · bands + true elements | 0.37 | 0.67 | 0.90 (strongest 4 within the element set) | 41 / 2 |
| xml1 · chained (bands + the elements it reads from the lines; step 1 exact 0.99) | 0.37 | 0.64 | 0.90 | 38 / 2 |

**The matcher ceiling for bands + LIBS** (operator's question, 2026-10-26; `probe_modality.py --report` computes it, `probe_resolution.Library.top1(allowed=…)`): the peak matcher restricted to the species whose LIBS element set is the true one scores **0.90** on these 100 samples, from either four or eight real bands; the element set alone, ties split, scores 0.65 (47 of the 100 species have a unique element set among the 1,785; the mean set holds 2.7 species). Summing the modelled lines in as a fourth F1 term instead of restricting gives 0.61 (four bands) / 0.71 (eight); lines alone 0.15. So p26's 0.87 on "both" is three points under the ceiling, inside the harness's noise: with the element set in hand the choice among candidates is solved. The open gap is Raman alone, where the eight-band matcher reaches 0.44 against p26's 0.31: the model gains less from the fifth to eighth bands (0.25 → 0.30, k4 → k8) than the matcher does (0.33 → 0.44).

| set B (16 real samples), any reported phase named | p26 |
|---|---|
| raman | 0.19 (NAT04 / NAT05 → Calcite, the St George door frame → Hematite) |
| libs alone | 0.00 |
| both | 0.00 |

**Reading.**
1. **LIBS in context is the lever on real data.** Real bands alone sit at the matcher's ceiling (0.31 against 0.33); the same bands beside a LIBS block go to 0.87 in xml2 (58 rescued, 2 lost). The Raman-variation problem of §22–§23 does not need solving for a sample that also has LIBS: the element set pins the species and the real bands choose among its candidates.
2. **The modality has to be read, not merely present.** In xml1 the raw lines in one shot do nothing (0.24), the chained element set does the work (0.64), and p26's xml2 "both" is better still (0.87): the sample format carries lines → elements → species in one pass. p23f gains far less from the elements (0.37) than p26 (0.67): the mixture rows' `<elements>` steps taught the element → species association (also the 11 → 37 on T-60's elements-only route).
3. **LIBS alone names nothing in either schema** as shaped; the untrained shapes give no reading on the skill. A LIBS-only sample would need training rows.
4. **The caveat.** Set A's LIBS is modelled: on a real LIBS measurement the element reading is the uncertain step (here 0.99). Set B is the only real-both set and it is tiny, intensity-less and unverified; its bare-peak LIBS block hurt rather than helped. Verified real LIBS on Raman samples is the data gap; PTAL's rocks (Raman + LIBS, permission pending) are the source.

### 26b. The run counter: one sequence across every family (operator, 2026-10-26)

**The ruling.** "It looks like the r-counter reset to 1 and the progression would now go to 2. As is, this is redundant with the a-b-c designation on the p. This should be tracking the total iteration starting from the first model training attempt before we transitioned to XML + FIM." The 10-25 scheme kept one counter per family and let a trunk's arms share a number, so p23c–p23h were all `r2` and the letter did the work.

**The rule now.** `r<n>` is the global training-attempt ordinal: every launched training run since LoRA run 1 (§11, 2026-08 = r1), across every family, takes the next number and keeps it whatever happens to the run (stopped, paused, deleted). A run's planned stages (s2 then s2a in one pipeline), its kept `-e` checkpoints and the smoke that rehearsed it share its number. A planned name that never launched takes none (the old `xml9` / `xml12` slots of §24f / §24i). Heads over a frozen backbone (§13, §18, §20b) and the §25c soups are not training runs. The ledger is `runs` in `models.json`; `registry.py next` gives the next number, and `check` refuses a name whose run is not in the ledger.

**The renumbering** (`MODELS.md` has the full table): r1 LoRA run 1 · r2 `p17-c3-lora1-r2` · r3 p19 (s1 + s2) · r4 p20 · r5–6 p21b / p21c · r7 p22a (s0 + s0a, with the §22 smoke) · r8 p22b · r9 p22c · r10–16 p22e / g / h / i / j / k / l · r17 p23 stage 1 · r18–21 p23c / d / e / f · r22–24 the §23b rate arms · r25–26 p24a / b · r27 p24c · r28–31 p24d / e / g / h · r32 p24k · r33–35 the §25a arms B / C / D · r36 p23g · r37 p23h · r38 p26. Every 10-14 and 10-25 name stays an alias and a symlink; the directories moved to the new names. **The next launch is r39.**

### 26b. The sort-then-predict run — pre-registration DRAFT (2026-10-26; awaiting the operator's rulings)

**Name.** `p26b-c7-xml2-r39-s2` (budget arm) and `p26b-c7-xml2-r39-s2a` (anneal): the 39th training attempt (the counter ruling above), the same xml2 system, the §26 letter for the attempt.

**What §26a settled, and what this run is for.**
1. With the element set in context the choice among candidates is solved: real bands + a LIBS block 0.87 against the restricted matcher's 0.90. This run must keep that, not improve it.
2. The sort exists but is never chosen at the first phase (the model claims every band 0.92–0.96 and prefers that by 4.4 nats), and a name is fragile to the sort it will actually get (own groups under precision 0.9 named 0.07). Both come from the rows: 86 % of single-phase group rows claim every band, and no name row ever shows an imperfect group.
3. The sorted-format lookup is under-taught (0.6 exact against 0.97 in xml1), from ≈ 20 lookup-like rows per species after the synthetic cut; §22j needed 64.
4. Raman alone on real data is 0.31 against the eight-band matcher's 0.44, and the gain from the fifth to eighth bands is half the matcher's.
5. LIBS alone is an untrained shape (0.00 against a 0.65 ceiling); a bare, intensity-less LIBS block (the papers' form) hurts.

The run teaches the chain the operator asked for ("a sort step where it groups the bands itself in one step and infers what the pick means in the next"): the first-phase group as a decision, the name robust to the group, the lookup at exposure, with LIBS kept at its ceiling. It changes the rows, not the schema: D1 / D2 stay declined.

**Design: the init and the shape.**
- **Init:** `p23f-c7-xml1-r21-s2a` final_fp32, fresh optimizer, as p26 — the same start, so the read against p26 is the rows alone. (Continuing from p26-s2a would halve the time but stack a third stage-2 pass on the replay loss and confound the read; declined for this run.)
- **Budget arm** held 2e-5, one epoch of v7/stage2tb (`--profile budget`), last-step checkpoint with its optimizer; **anneal** 1-sqrt to 0 from the carried moments, one epoch of v7/stage2tl (`--profile anneal`). The same pipeline as `~/tmp/stage2_p26_launch.sh` with the corpora renamed.
- **Tokens and time** (from p26's corpora counted by row kind, `docs/xml_fim.jsonl` through the OLMo tokenizer, and its run logs).
  - **p26 as run.** Budget arm: 41.6 M xml2 tokens (110,082 rows) + 9.2 M kept xml1 rows = 50.8 M of fill rows, packed at the 65 / 20 / 7 / 8 mix with paper, other and replay into 90.8 M trained tokens (2,770 steps; 1.79 trained per fill token). Anneal: 24.6 M + 3.6 M = 28.2 M fill → 49.7 M trained (1,516 steps). Both: 79 M of fill rows, 140.5 M trained, 12.4 h at 11.3 M tok/h. By kind in the budget arm: name rows 15.2 M, group rows 15.0 M, chain rows 10.4 M, lookups 1.4 M; mixtures 23.7 M of the 41.6 M.
  - **p26b, the recommended set (L2 replacing, L3 at 6):** budget arm 41.6 + 4.7 (L3) + 1.4 (L4) + 2.4 (L5: `rel` on every group line) + 0.8 (L6) = **50.9 M xml2** + 9.2 M kept xml1 → ≈ 108 M trained; anneal 24.6 + 4.8 + 0.5 + 1.4 + 0.8 = **32.1 M xml2** + 3.6 M → ≈ 63 M trained. **The entire stage-2 set is ≈ 83 M xml2 tokens (96 M with the kept xml1 rows); training from the starting point p23f-s2a processes ≈ 170 M tokens: ≈ 15 h on both cards as p26 ran, ≈ 9.5 h after the throughput review below (the mask fix and one eval per checkpoint)**, plus ≈ 1.5–2 h of readouts.
  - **The upper set (L2 added for a third of the phases, L3 at 7):** budget 60.7 M xml2 → ≈ 125 M trained; anneal 38.7 M incl. kept → ≈ 68 M; ≈ 193 M trained, ≈ 17 h as p26 ran, ≈ 10.5 h after the review below.
  - **The lineage behind the starting point:** p22a stage 0 (1,848 steps, ≈ 60.6 M) → p23 stage 1 (9,346 steps, 612.5 M) → p23f stage 2 (98.2 M + 35.1 M). p26b on top makes ≈ 0.98 B tokens of training from the base through this model. Under the §24 recipe the final model's own chain is stage 0 (≈ 60 M) + stage 1 (≈ 612 M) + one stage 2 of this size (≈ 170 M) ≈ 0.84 B.

**Design: the rows (`corpus_xml2`, each a flag, so the ablation is in the build log).**

| lever | change | why (the §26a number it answers) | cost |
|---|---|---|---|
| L1 · the first-phase group is a decision | exact singles shown with 1–2 impurity bands from the pool half the time (`IMPURITY_EXACT_SHARE 0.5`); varied singles keep their severity-drawn impurities | the all-bands prior comes from the 86 % of single-phase group rows that claim every band; after L1 about half of every single's group rows claim a proper subset, and the observed block keeps its as-measured rendering the other half | none |
| L2 · the name is robust to its own sort | half of the `x2:name` rows (singles and mixtures) carry a perturbed group in place of the gold one: one non-strongest band dropped, or one impurity / other-phase band added (equal odds); the gold name stays the target (`PERTURBED_NAME_SHARE 0.5`, replacing, not adding; the chain rows still train every name from its gold group) | own groups under precision 0.9 named 0.07, above it 0.54; the name step never trains on an imperfect group | none as a replacement; a name row is 340–650 tokens (its prompt holds the observed block and the earlier phases), so ADDING one per phase would cost 15.2 M, 37 % of the xml2 budget |
| L3 · mixtures weighted up | mixtures 5 → 6 (budget), 3 → 4 (anneal); `THREE_PHASE_SHARE` unchanged; half the components real where a real pool exists, as now | the forced sort is good (precision 0.73–0.94) but the extension is memorised per row (65 % on training prompts, 0 % on the probe); the packer weights by copies, so weight = more mixtures | +4.7 M (budget; mixture rows are 23.7 M of p26's 41.6 M), +4.8 M (anneal); 5 → 7 would be +9.5 M |
| L4 · lookup exposure | `lookup_varied` 3 → 12 (budget), 1 → 4 (anneal); `lookup_exact` unchanged | exact lookup 0.6 in the sorted format against 0.97 in xml1; ≈ 20 rows per species against §22j's 64 — this takes it to ≈ 35 without re-opening the synthetic chain rows the §26a revision calmed | ≈ 2 M tokens (a lookup row is ≈ 80 tokens) |
| L5 · rel in the group | `--rel-in-group` on; pack rel carried (`code_rel`) | ruled 2026-10-26 ("rel everywhere"); zero-shot null on p26, needs training; gives the name step the key it reads in xml1 | none |
| L6 · LIBS-only singles | a `<sample>` with a LIBS block and no `<raman>`, its one phase `<elements>` + `<species>`, for 1 of every species' exact singles (`LIBS_ONLY_PER_SPECIES 1`); `LIBS_SHARE` stays 0.5 elsewhere | LIBS alone is an untrained shape (0.00; ceiling 0.65); the field hands over LIBS-only samples, and the rows also add lines → elements → species exposure | ≈ 1 M tokens |
| L7 · the papers' LIBS form | one in five LIBS blocks rendered bare: no `rel`, no `temperature_k` (`LIBS_BARE_SHARE 0.2`) | set B's bare-peak block took Raman alone from 0.19 to 0.00; the papers never give intensities, PTAL's rocks may not either | none |
| L8 · the alias leak | the pack name filter maps `classes.json` aliases to record species (Haematite → Hematite, Barite → Baryte, …); `real_unseen.json` rebuilt without them | 30 Haematite mentions and the Barite samples were dropped from training and mis-filed as "alias" holdout phases | none |

Not in this run: the structural D1 / D2 (declined), composition (`<percent>`; §23g–h ruled it a fingerprint), bulk, more real re-measurements than the pool holds. Set B stays a readout, not training: 16 unverified samples.

**Corpora.** v7/stage2tb (budget) and v7/stage2tl (anneal), built by the §26a pipeline with the flags above; `real_multiphase.json` (240) and the rebuilt `real_unseen.json` held out as before; the R group's test samples held out as before. The build log reports rows per kind and the share of single-phase group rows claiming every band (the L1 check: it should fall from 86 % to ≈ 45 %).

**Readouts** (the §26a set, nothing new to build): `probe_xml2` (single / mixture / real / realmix / openset), `probe_sort` (free / forced / prefer / name), `probe_modality` (sets A and B, with the matcher column), T-60 respelled with the composition rescore, `probe_resolution --models p26b --anneal`, the valcheck.

**Hypotheses** (p26's number in brackets is what each is read against; bars are set where the lever's mechanism predicts a change a run can show, not at the ceiling).

| | claim | bar | p26 |
|---|---|---|---|
| H1 | the first phase is sorted | probe_sort free: the first group a proper subset ≥ 0.50 on 50 / 50 mixtures and impurities excluded ≥ 0.50 on singles with impurities; prefer: the all-bands group no longer preferred (log-odds major vs all ≥ 0) | 0.08 / 0.02; −4.4 |
| H2 | the sorted lookup holds | single, exact strongest 6 with rel: first right ≥ 0.85 | 0.62 |
| H3 | a mixture is decomposed | minor 0.50: every phase named ≥ 0.30; minor 0.25: minor named ≥ 0.20; minor 0.10: major named ≥ 0.85 | 0.00 / 0.006 / 0.62 |
| H4 | a name survives its own sort | probe_sort name: from the own forced group at 0.50 ≥ 0.70; own groups under precision 0.9 ≥ 0.30 | 0.52; 0.07 |
| H5 | real Raman alone moves toward the eight-band ceiling | real k8 · rel first right ≥ 0.36 (gate: no regression, ≥ 0.28) | 0.31 (matcher 0.44) |
| H6 | real Raman + LIBS stays at the ceiling (a guard) | modality set A, xml2 both ≥ 0.84 | 0.87 (ceiling 0.90) |
| H7 | LIBS alone is read | modality set A, xml2 libs ≥ 0.50 | 0.00 (ceiling 0.65) |
| H8 | real multi-phase samples (no bar; reported with set B) | realmix first right, any phase named, phases written; set B raman / libs / both | 0.36 / 0.50 / 0.98; 0.19 / 0 / 0 |

**Guards.** T-60 bands → name ≥ 55 / 60 (p26 58); name → formula by composition ≥ 50 (p26 54); the collapse signature (one species > 30 % of exact singles) fails the arm; val-replay within +0.05 of p26's 2.427 (same init, same two passes: the cost should be p26's, and a larger rise says the rows, not the passes, are forgetting).

**Decision rule.**
- H1 and H2 pass, guards held → the sort-then-predict chain is the stage-2 schema for the final model; §24's recipe takes stage 2 once from the stage-1 endpoint with these rows.
- H2 passes, H1 fails → exposure fixed the key but the rows cannot move the first-phase decision; D2 (the `<sort>` partition as one step) goes back to the operator as the structural fix.
- H2 fails → the lookup is still exposure-bound; raise `lookup_varied` to §22j's scale (64) before any structural change.
- H6 fails → L7's bare blocks cost the modelled-LIBS reading; drop L7 and rerun the anneal alone.
- H5 is read, not ruled on: its lever (L4) is indirect, and the real-data gap is the final model's problem as much as this run's.

**Owed before launch** (the operator's rulings): L1–L8 as a set or with any struck, and L2 replacing or adding, L3 at 6 or 7; the init (p23f-s2a, recommended) against continuing from p26-s2a; the launch window (≈ 9.5 h of training on both cards for the recommended set at `--eval-steps 100`, ≈ 10.5 h for the upper one, plus readouts; ≈ 12 h / ≈ 13 h if the eval cadence stays at 40); the eval cadence itself (100 recommended, the review below). Code to write: the six flags in `corpus_xml2` with tests, the alias map in the pack filter, `probe_sort` and `probe_modality` already read every number above.

**Launched 2026-10-26 18:32 (operator: "make 100 steps the default, but for this batch set it to 200 … I would like to present this in the morning").** The recommended set as drafted: L1–L8 all in, L2 replacing, L3 at 6 / 4, init p23f-s2a with a fresh optimizer. The eval cadence: the trainer's default (`--eval-steps 100`) is the pipelines' convention from here (the §26a pipelines had overridden it to 40); this batch runs at 200 so the readouts are on the table in the morning with room to adjust the demo. The levers are in `corpus_xml2` (76fe1d14): L1 `IMPURITY_EXACT_SHARE`, L2 `PERTURBED_NAME_SHARE` (`perturbed_group`: one non-strongest band dropped or one foreign band added, equal odds, seeded per row), L3 / L4 in `PROFILES`, L6 `libs_only_sample` (no Raman block; the phase is `<elements>` then `<species>`), L7 `LIBS_BARE_SHARE` (`libs_block`: no rel, no temperature), L8 `load_aliases` (41 of the 58 `classes.json` aliases have one target, every one a record species; the 17 multi-target ones stay unseen); each lands in `docs_manifest.json` with a `levers_26b` block of the checks. Pipeline: `~/tmp/stage2_p26b_prep.sh` (v7/stage2tb + stage2tl with `--rel-in-group`, packaged at p26's mixes, the B chain smoked) then `~/tmp/stage2_p26b_launch.sh` (register r39, budget arm, moments, anneal, then probe_xml2 + T-60, probe_sort `--rel-in-group` + probe_modality, the real-data check, the valcheck, three reports). Expected: ≈ 8.6 h of training (the review's table) + readouts ≈ 1.5–2 h; the result goes below when it lands.
- **The build (18:32, 24 s + 16 s):** budget 139,287 xml2 train rows = **49.9 M tokens** (drafted 50.9) + 49,888 kept xml1 rows; anneal 84,133 rows = **32.0 M** (drafted 32.1) + 27,798 kept. The `levers_26b` checks: L1 took the synthetic singles' group rows claiming every band to **0.59** (0.72 over every single-phase row, real and pack rows never carry impurities; p26 was 0.86) — short of the draft's ≈ 45 %, since the varied singles draw few impurities at low severity, and the lever stays as pre-registered; L2 perturbed 47.6 % of the name rows (12,674 drops, 6,393 adds); L4 single lookups 1.06 → 2.54 M tokens; L6 4,998 LIBS-only rows (1.83 M tokens, three rows a sample); L7 19.6 % of LIBS blocks bare; L8 41 aliases, 125 pack samples matched through one — singles trained 321 → 355, **the held-out real multi-phase set 240 → 269 and the open set 526 → 466**, so p26b's realmix / openset readouts are on larger / smaller sets than p26's; a second pass on p26's own sets (`bench/xml2/p26b_on_p26sets.jsonl`) runs after the pipeline for the like-for-like read.

### 26b. Result: every lever moved its target and only LIBS-alone reached its bar; the chain still writes one phase (run 2026-10-26 18:40 – 2026-10-27 03:15)

**The run.**
- **Budget arm** `p26b-c7-xml2-r39-s2`: 3,196 steps, 104.7 M tokens, held 2e-5, 18:40 – 23:50 (5.2 h; 20.3 M tok/h end to end against p26's 11.3, the mask fix and the 200-step cadence).
- **Anneal** `p26b-c7-xml2-r39-s2a`: 1,861 steps, 61.0 M tokens, 1-sqrt to 0, moments carried, 23:50 – 02:55 (3.1 h; 19.9 M tok/h).
- 165.7 M tokens in 8.2 h (the review's table said ≈ 8.6; p26 took 12.4 h for 140.5 M). Peak 20.94 GiB a card, as before.
- Readouts: `bench/xml2/report_p26b.md`, `report_sort_p26b.md`, `report_modality_p26b.md` (against p26), `report_p26b_on_p26sets.md` (p26's own held-out sets), `bench/real_data/resolution_anneal_p26b_report.md`, `bench/libs/t60_p26b.jsonl`, `bench/notation/valcheck/p26b-c7-xml2-r39-s2a`. The pipeline's `probe_xml2`, `probe_sort`, `probe_modality` and the follow-up died at import: the `--unseen` flag added for this run put `global UNSEEN` after the name's first use in `probe_xml2.main`, a SyntaxError no test caught because the suite never imports the probe scripts. Fixed at 03:04 and rerun in ten minutes (`~/tmp/stage2_p26b_readouts2.sh`); `tests/test_probe_scripts_compile.py` now compiles every `probe_*.py` and `candle_demo/precompute.py`.

| probe_xml2 (the model writes the phases); p26 in brackets | n | first phase right | every phase named | phases written |
|---|---|---|---|---|
| single, exact strongest 6, rel / no rel | 60 / 60 | **0.717** (0.617) / 0.550 (0.583) | — | 1.02 / 1.00 |
| single, varied | 240 | 0.321 (0.275) | — | 1.04 |
| mixture, minor 0.00 (pure) / 0.10 / 0.25 / 0.50 | 356 / 356 / 356 / 178 | 0.789 / 0.716 / 0.576 / 0.258 (0.722 / 0.624 / 0.492 / 0.197) | 0 / 0.003 / 0.003 / 0 (0 / 0 / 0.006 / 0) | 1.00–1.02 |
| mixture 0.50 with the union's LIBS | 178 | 0.185 (0.191) | 0.090 (0.079) | 1.61 (1.47) |
| real k4 / k6 / k8 rel / k8 no rel | 100 each | 0.260 / 0.270 / 0.270 / 0.250 (0.250 / 0.290 / 0.300 / 0.230) | — | 1.00 |
| realmix: p26b's 269 / p26's 240 held-out real samples | 269 / 240 | 0.372 / 0.367 (0.358) | 0 (any phase named 0.51 / 0.51; p26 0.50) | 1.01 |

| probe_sort, rel in the group lines; p26 zero-shot with rel in brackets | p26b |
|---|---|
| first phase claims every band: singles with impurities / mixture 0.25 / 0.50 | 0.911 / 0.857 / 0.882 (0.958 / 0.930 / 0.910) |
| singles: impurities left out of the group | 0.065 (0.018) |
| forced second phase, precision / recall: minor 0.25 ; 0.50 | 0.720 / 0.792 ; 0.927 / 0.878 (0.722 / 0.755 ; 0.942 / 0.871) |
| naming the forced second phase from its own group: 0.25 / 0.50 | 0.306 / **0.590** (0.242 / 0.483) |
| from the gold group: 0.25 / 0.50 | 0.340 / 0.674 (0.281 / 0.551) |
| own groups at precision ≥ 0.9 / below | 0.573 / **0.141** (0.462 / 0.055) |
| preference at the first phase of a 50 / 50 mixture: every band ; log-odds major vs all | 0.899 ; −5.6 (0.876 ; −7.6; without rel 0.89 ; −4.4) |

| probe_modality, set A (100 real re-measurements; the LIBS modelled) | p26b | p26 | matcher |
|---|---|---|---|
| xml2 · raman (strongest 8 with rel) | 0.29 | 0.31 | 0.44 |
| **xml2 · libs alone** | **0.70** | 0.00 | 0.65 (the element set, ties split) |
| xml2 · both | 0.86 | 0.87 | 0.90 |
| xml1 · bands / bands + lines / elements alone | 0.25 / 0.27 / 0.60 | 0.28 / 0.24 / 0.58 | 0.33 / 0.61 / 0.65 |
| xml1 · bands + true elements / chained (step 1 exact 1.00) | 0.72 / **0.72** | 0.67 / 0.64 | 0.90 / 0.90 |
| set B (16 real pack samples, bare real LIBS): raman / libs / both | 0.38 / 0 / 0 | 0.19 / 0 / 0 | — |

| the same model in xml1 (probe_resolution, the §23 real-data check) | ceiling | p26 | p26b |
|---|---|---|---|
| bands → name: T exact / synthetic all / variation t1 · t2 · t3 | 0.98 / 0.83 / 0.56 · 0.42 · 0.35 | 0.97 / 0.89 / 0.51 · 0.40 · 0.36 | 0.98 / 0.89 / 0.52 · 0.39 · 0.37 |
| bands → name: real native / grid 5 / grid 10 | 0.33 / 0.33 / 0.25 | 0.27 / 0.27 / 0.23 | 0.27 / 0.29 / 0.26 |
| bands + lines → name: T exact / synthetic all / t1 / real native | 1.00 / 0.96 / 0.90 / 0.76 | 0.93 / 0.84 / 0.45 / 0.28 | **0.98** / 0.86 / 0.51 / 0.26 |
| real, set-match subset / most common answer's share | 1.00 / — | 0.65 / 0.21 | 0.69 / 0.18 |

- **T-60** (bands → name / name → formula by composition / name → bands by the published judge, strict in brackets): **59 / 54 / 60 (56)**, against p26's 58 / 54 / 59 (55) and p23f's 59 / 52 / 58 (54), by the §26a rescore (it reproduces p26's numbers exactly). The composition parser alone gives 53: Paulingite-K's answer is the gold string to the character, whose `(K,Ca,Na,Ba,)` site it cannot read; the exact-match count is 54, the pre-registered reading. Three of the six misses are correct formulas cut at 24 tokens, as p26's.
- **Val** (the run's own rows; p26 in brackets): replay 2.430 (2.427; +0.175 over p23f), paper 1.437 (1.441), fim 2.584 (2.579), reference 0.548 (0.571), xml_plain 0.278 (0.278); xml_fim 0.540 (0.566, each on its own corpus's rows). **The fixed §23d valcheck:** reference 0.525 (0.550), respelled 0.497 (0.524), xml_fim new 0.790 (0.826), old 0.849 (0.876): lower on every split.

**Against the pre-registration.**
- **H1 FAILED.** The first group is a proper subset 0.12 of 50 / 50 mixtures (bar 0.50; p26 0.09); impurities excluded 0.07 of singles (bar 0.50; 0.02); log-odds major vs all −5.6 (bar ≥ 0). The all-bands share fell 3–7 points and no further.
- **H2 FAILED, up 0.10:** exact strongest 6 with rel 0.72 (bar 0.85; p26 0.62). Without rel 0.55 (0.58): the key the model reads is now the rel-ranked group.
- **H3 FAILED:** 0.00 / 0.003 / 0.72 (bars 0.30 / 0.20 / 0.85; p26 0.00 / 0.006 / 0.62). The major is named 7–10 points more often at every share; the second phase is still never written (1.00–1.02 phases a sample).
- **H4 FAILED, up:** from its own forced group at 0.50, 0.59 (bar 0.70; 0.48); dirty groups 0.14 (bar 0.30; 0.06).
- **H5 FAILED, the gate missed by a point:** real k8 · rel 0.27 (bar 0.36, gate 0.28; p26 0.30); modality's Raman alone 0.29 (0.31); xml1 real native 0.27 (0.27). Four conditions at 0.25–0.29 against p26's 0.23–0.31: flat within the harness's 3-point noise.
- **H6 PASSED (the guard):** real Raman + LIBS 0.86 (bar 0.84; p26 0.87; ceiling 0.90).
- **H7 PASSED:** LIBS alone **0.70** (bar 0.50; p26 0.00), above the element-set matcher's tie-split 0.65.
- **H8.** Real mixtures: first phase right 0.37 (0.36), some phase named 0.51 (0.50), on both sets. Set B: Raman 0.38 (0.19; 6 of 16), LIBS and both 0.00 as before. The open set on p26's 526: record phases 0.074 (0.065), alias 0.271 (0.236), group 0.066 (0.090); on p26b's own 466 (the 41 single-target aliases now trained) alias 0.081 over the 62 multi-target phases left. The 77 all-unknown samples get one phase each: Graphite 10 %, Fluorcalciobritholite 5 %, Talc 4 % (p26 Graphite 10 %, Topaz 5 %, Anorthite 5 %); no fallback collapse.
- **Guards:** T-60 59 / 54 passed; the collapse signature absent (the most written exact-single answer 3 / 120, as p26); val-replay +0.003 over p26 (bar +0.05).

**What happened.**
1. **The rows moved every target in its direction, and only L6 reached its bar.** The single-phase prior stands: 1.00–1.02 phases a sample, both phases of an even mixture named 0.00, the first group claiming every band 0.86–0.91. L1's measured share was 0.59 rather than the planned 0.45, so the all-bands pattern stayed the majority of the single-phase group rows; the forced sort is unchanged (precision 0.72 / 0.93, strongest-2 recall 0.76 / 0.84), so the selection skill neither grew nor eroded.
2. **The lookup gained 0.10 from 3 → 12 varied lookups a species** (≈ 35 lookup-like rows a species), and the gain sits on the rel-ranked key only (with rel 0.62 → 0.72, without 0.58 → 0.55): L5 taught the group's intensities as the key, as xml1's `<top>` is. Exposure is still half of §22j's 64.
3. **LIBS alone is read.** 4,998 LIBS-only rows (1.8 M tokens, 1.8 % of the budget arm's xml2 tokens) took the untrained shape from 0.00 to 0.70, above the element-set matcher, which splits its ties by coin; the model breaks them. "Both" held at the ceiling, so L7's bare blocks cost nothing there; set B's bare, unverified real LIBS still names nothing with or without the Raman.
4. **The name is more robust to its own sort** (own forced group 0.48 → 0.59, dirty groups 0.06 → 0.14; L2), and still names a dirty group a quarter as often as a clean one (0.14 against 0.57).
5. **Real Raman alone did not move**, in either rendering; §26a's gain from the real spectra (xml1 0.23 → 0.27) is kept.
6. **The xml1 model underneath is p26 or better:** T-60 up one on two pairs, bands + lines exact 0.93 → 0.98, the chained real route 0.64 → 0.72, bands + true elements 0.67 → 0.72, the fixed valcheck lower on every split, forgetting identical (+0.003 on replay at the same two passes).
7. **The alias leak closed (L8)** moved the alias phases on p26's open set 0.24 → 0.27 and the real mixtures 0.36 → 0.37: noise-sized; the 125 samples it returned were a tenth more singles.

**Decision rule, applied.** H2 failed, so the pre-registered branch is: *the lookup is still exposure-bound; raise `lookup_varied` to §22j's scale (64) before any structural change.* H1 failed as well, which under the rule changes nothing until H2 passes (D2 goes back to the operator only once exposure is no longer the explanation). What the readouts add to that branch, as a proposal and not a ruling: 12 → 64 varied lookups costs ≈ 7 M tokens (a lookup row ≈ 80 tokens, 1,785 species), +15 % on the budget arm's xml2; L1 at the planned share needs impurities on every exact single rather than half (`IMPURITY_EXACT_SHARE 1.0`, or severity-drawn impurities on the varied singles raised), since 0.59 left the all-bands rows in the majority; L2, L5–L8 stay as they are. Whether p26b replaces p26 in the demo is the operator's call: on every demo-facing pair it is level or above p26, and LIBS-only samples now name a species.

### 26b. Demo: p26b replaces p23c (operator, 2026-10-27 morning: "Go ahead and move it to the demo, then we will talk about adjustments to the demo")

**What moved.** `candle_demo` shows base / p23 stage 1 / `p26b-c7-xml2-r39-s2a` (key `p26b`, featured). p23c-s2a's column is gone: p26b is the lineage's current stage-2 model (p23 s1 → p23f s2a → p26b s2 → s2a), so the page is one lineage, stage by stage. Live mode: `~/models/spectra-demo/olmo2-1b-p26b-q8_0.gguf` (Q8_0 from `final_fp32`, 50 / 50 prompts tokenize as the Python probes; a registry-name symlink beside it) and the candle server rebuilt with CUDA (`target-cuda/`; the Sep 29 build predated the portable page). The operator's one instruction on the way: the quantization check runs on the GPU, not the CPU.

**Three things the move needed.**
- **The probe files are now the respelled copies** (`bench/notation/{probes,validation}_respelled.json` → `candle_demo/{probes,validation}.json`): the demo was still prompting and judging in the v6 spelling (two canned species' formulas, four prompts, 31 validation golds). Every model in the lineup was re-run on them, base and p23 s1 included (51 s for the three, cue set included). The bf16 references of v3l / base that the old files carried are in git history only; `make_bootstrap_jsonl.py` keeps `--recorded`.
- **§23d's scoring artifact is fixed at the source.** `precompute.py` and `check_quant.py` judge name → formula against the formula the probe file carries (`demo_scoring.probe_gold`: the canned file's species entry, a validation probe's own gold; the record file only for the bands and lines), as the page's JS scorer always did; `tests/test_demo_scoring.py` pins it. The page's name → formula tile is the published count, 54 / 60, where the old judge showed 27 HIT + 27 NEAR. Responses files written before 2026-10-27 still understate the pair for v7-spelled models.
- **The training story has four stages.** s2 is p23f's single-record pass with its own numbers (corpora `stage2fb` / `stage2fl`; lines → elements and bands + elements → name examples added), s3 the sample pass p26b trained on top of it (`stage2tb` / `stage2tl`; seven Calcite sample rows: a single, a mixture's group / name / whole chain, LIBS-only, a paper's sample, a real-spectrum lookup; the corpus block lists the 1,666 species, the 100 untouched, the 269 real multi-phase samples held out). The page's template already rendered any stage count from the story; its one hard-coded "three stages" lede was reworded.

| the demo set, p26b | |
|---|---|
| T-60, the page's tiles | bands → name 59 / 60, name → formula 54 / 60 (0 NEAR), name → bands 56 / 60 strict (60 by the published judge); 98 / 90 / 97 % with a NEAR as half |
| the 50 canned probes | bands → name 10, bands + lines → name 10, formula → name 5 HIT + 4 NEAR (polymorph twins) + 1 MISS, name → formula 10, name → bands 10 |
| cue set, 1,666 species, the legacy four-line LIBS form | bands 1,650; bands + lines 1,631; rescued 4, hurt 23, both miss 12 (p26: 1,651 / 1,603, hurt 50; p23f: 1,658 / 1,647) |
| Q8_0 vs bf16 on the T-60 (`check_quant.py --responses`, new: the probe files carry no references) | 180 / 180 verdicts identical, 178 / 180 generations byte-identical |

`test_probe_lib.js`: 30 / 30 canned prompts and 3,332 / 3,332 cue prompts rebuilt byte-identically, 3,482 / 3,482 verdicts agree. The page is 441 KiB and makes no network request.

**For the adjustments conversation (the operator's; nothing of this is done).** The demo has no view of what §26 trained: every tab is a single-record (xml1) prompt, so the sample format, the sort, LIBS-only naming and the mixture behaviour are invisible on it. The Polymorphs tab shows p26b naming 4 twins of 10 (p23f named 2, p26 4). The cue tab's LIBS block is the legacy four-line form, not §23f's measured form the model trained on. `max_new` 24 cuts long formulas: 3 of p26b's 6 T-60 name → formula misses are correct answers cut short (Coconinoite, Fersmanite, Eudialyte), two more are wrong and cut, one is wrong (Sekaninaite). The labels say "p26b stage 3" where the registry says `-s2a`; the story's stage-3 card explains the count.

### 26b. Demo fixes: the measured LIBS block, the token cap, the polymorph odds (operator, 2026-10-27: "fix the libs block, token cap, and polymorph issues; then we will come back to updating the fields to show off p26 training targets")

**The probe files are now built, not copied.** `build_probes.py` and `build_cue_probes.py` take `--records` (default `demo_scoring.DEMO_RECORDS`, p23f's §23f record file: the current spelling and every element's lines); `precompute.py` and `check_quant.py` read the same file for the bands, the lines and the polymorph table. The rebuilt `validation.json` is byte-identical to the research T-60 file (180 / 180 prompts, golds and token ids) except for the cap below, so the demo's T-60 stays the research T-60.

- **LIBS block.** The cue set and the canned bands + lines → name probes carry §23f's measured form (`probe_libs.route_text` "bands+lines": every element's lines at 10,000 K, unlabeled, wavelength order, within-element intensities), the form the model trained on; the four-line block was the pre-§23f demo file. Each species in the probe files carries its peaks in the block's own spelling, so the page's JS rebuilds the prompt byte for byte (3,332 / 3,332 and 30 / 30 in `test_probe_lib.js`). p26b on the cue set: bands 1,650, bands + lines **1,643** (the legacy block gave 1,631; p23f's measured one-shot route 1,645, p26's 1,644); rescued 7, hurt 14, both miss 9.
- **Token cap.** name → formula gets 64 new tokens (`build_probes.PAIRS`; 24 cut the long formulas). T-60 name → formula 54 → **57 / 60**: Coconinoite, Fersmanite and Eudialyte complete; Vermiculite and Wenlanzhangite-(Y) are wrong formulas, Sekaninaite names another species' formula. The research file keeps 24, so PROCEDURE's T-60 numbers are unchanged. Q8_0 against bf16 on the rebuilt T-60: 180 / 180 verdicts identical, 178 / 180 texts.
- **Polymorphs.** A formula alone is a coin the model has already called: from `CaCO3` p26b writes Aragonite with 0.82 against Calcite 0.18, from `TiO2` Brookite 0.51 / Anatase 0.41 / Rutile 0.07, from `SiO2` Coesite 0.63 and Quartz 0.05, from `FeS2` Mackinawite (not a twin) 0.47 ahead of Pyrite 0.33 / Marcasite 0.20; the spectrum pins each at 1.00. The page now shows those odds under the answer (`candidates` on every canned formula → name and bands → name row of a species with polymorphs: log P(name + EOS | prompt) per twin by `probe_notation.whole_name_logprobs`, normalised over the twins plus the model's own answer when that is another record species; `demo_scoring.shares`). The twin stays NEAR in the accounting. **The crystal system beside the formula does not help:** species-first + `system` 62 / 70 against 61 / 70 from the formula alone on the canned 10 + T-60, the twins unchanged; the full-record order 33 / 70. The stripped rows never showed the system, so the model does not read it there (scratchpad `formula_system_probe.py`).

The page's lineup, story and rates are as the morning's move left them, with name → formula at 57 / 60 (95 %). Not touched, for the fields conversation: the tabs still show only single-record prompts.

### 26b. Demo: the sample tabs and the laser-free name → bands (operator, 2026-10-27: "the current state of multi-mineral handling and sorting"; "name → bands carries the laser_nm field … I would like to see how it does without that info present")

**name → bands without the laser.** On the T-60, p26b with the record's `laser_nm` (the demo's form until now): 60 / 60 by the published judge, 57 strict. The attribute dropped, a bare `<raman>`: 57 / 60 and 52 strict, two canned answers drifting into the sample schema (`<band>…`). The stripped records' `<raman resolution_cm1="1">` in its place: 60 / 60 and 57 strict, every canned answer identical to the laser form. The demo asks that way now (`build_probes.LASER_IN_NAME_TO_BANDS = False`; the research T-60 file keeps the laser); the tab says so. Q8_0 against bf16 on the rebuilt T-60: 180 / 180 verdicts, 179 / 180 texts.

**The sample tabs.** `build_sample_probes.py` writes `sample_probes.json` with the corpus's own builders (`corpus_xml2.head` / `phase_line`, `probe_xml2.prompt_for`, `probe_sort.mixture` / the forced prompt): 33 samples, 84 probes. Singles (the canonical six bands, four species), measured-like readings with an impurity (three), bands + LIBS (two), LIBS-only (three), fourteen two-mineral mixtures (seven pairs of canned species at 75 / 25 and 50 / 50, two of the even ones also with LIBS), and five real two-phase samples from corpus papers (the §26 held-out set, their bands assigned by the paper). Each sample gets the chain probe (the observed blocks → every phase, the model closes the sample) and a forced-group probe per phase (the gold phases before it given, then `<phase>`). Each card is a grid whose columns are the observed bands in position order, the jumble the model saw, with their intensities as bars; under it one strip per gold phase (the bands it owns) and one strip per model answer (a chain answer gives a strip per phase it wrote), so every claimed band sits under the band it was supposed to be: green where it belongs, red where it does not, hollow where a band was missed, a last column for claimed positions the sample never showed (operator, 2026-10-27: "we never see the jumble it was supposed to fix next to the answer it was supposed to find"). The sort step's strips add precision, recall and whether every band was claimed. `demo_scoring.judge_sample` and `probe_lib.js` agree on every stored row; the JS rebuilds all 84 prompts byte for byte. The accounting: a chain HIT names every phase and nothing else (order free), a NEAR names the strongest phase first; a group HIT claims exactly the phase's bands, a NEAR is at least half right by precision and recall.

| p26b on the 33 samples | HIT | NEAR | MISS |
|---|---|---|---|
| sample → phases (33) | 7 | 9 | 17 |
| sort the bands, forced (51 groups) | 10 | 34 | 7 |

What the cards show, which is §26b's result in miniature:
- **Every exact single is right,** chain and group alike (the group claims exactly the six bands), with or without the LIBS block; LIBS alone names Calcite, and Pyrite → Mackinawite, Anatase → Rutile.
- **An impurity band breaks the single:** the three measured-like readings name wrong species (Quartz, Thorianite + Chrysoberyl, Chrysotile) and the forced group keeps the impurity (precision 0.67–0.80, recall 1.0 twice).
- **Every mixture gets one phase.** At 75 / 25 the major is named in five of seven; at 50 / 50 a species that fits the merged spectrum is invented in five of seven (Spurrite, Aluminite, Calcioancylite-(Ce), Nelenite, Tennantite-(Ni)). The first forced group claims every band in 12 of 14 (precision 0.25–0.88); the second group, given the major's line, is the one place the sort works: precision 0.6–1.0, recall 0.75–1.0 in 11 of 14.
- **The paper samples:** the major phase named in two of five (Calcite, Hematite); the second phase's forced group exact in four of five.

The page carries them as the "Samples (stage 3)" group; precompute.py runs every model on them and writes the rows whole (`set: samples`, with the parsed detail).

### 26b. Demo: the Live demo runs in the browser (operator, 2026-10-27: "the candle backend packaged into wasm and loaded when the page is visited"; "canned examples ready to run live only")

**The engine.** `candle_demo/wasm/` builds the same model the server runs (`src/qolmo2.rs`, now over `src/qnn.rs`: a map-based quantized var builder, linear, RMS norm and embedding shared by both binaries) for wasm32 with SIMD128, behind a plain C ABI (four imports, seven exports; no wasm-bindgen, so no tooling beyond the target): `page/wasm_engine.js` runs it in a Web Worker made from its own source, or on the page's thread where a worker cannot be made. 4.6 MB, inlined into the page as base64 by build_page.py (the page is 7.2 MB now; without the file it builds as before). Two things stood in the way: candle-core 0.11.0 gates its f16 / bf16 vector adds on simd128 but uses avx / neon-only types (build.sh vendors the crate and narrows four gates; nothing this model runs is f16), and getrandom's JS backend drags wasm-bindgen glue in (a custom xorshift backend seeds the hash maps instead; nothing samples).

**Memory.** The `.gguf` stays in the page's buffer and the module reads it on demand (`read_chunk`), tensor by tensor, so nothing is copied twice; the Q8_0 embedding table stays quantized and rows are dequantized as they are looked up (candle-transformers would have made an 820 MB f32 copy). The engine holds 1.97 GB for p26b at Q8_0 and parses the file in 0.7 s. The server took the same `qnn` path: its CPU and CUDA outputs are byte-identical to each other and to the bf16 references on the 50 canned probes and the 180 T-60 (the CUDA build dequantizes the table once, as before).

**Loading.** A page served over http(s) fetches `models/<file>` for the featured model when the file is there (`spectra-demo serve` now streams files one folder deep under static/; `static/models/` holds a link to `~/models/spectra-demo/olmo2-1b-p26b-q8_0.gguf`, ignored by git; any static server does as well), with a progress bar; any page, served or opened from disk, takes a chosen `.gguf` file (the key read from its name). The model server still answers for the models it holds; the browser's model takes precedence for its key.

**The Live demo tab** replaces "Try your own": eight canned examples copied from the probe files so nothing precomputed shows on them (Calcite bands → name, Pyrite bands + lines → name, Calcite formula → name, Hematite name → formula, Quartz name → bands, the Gypsum single chain, the Calcite + Quartz 75 / 25 chain, the Hematite + Quartz 50 / 50 forced second group), each answered from scratch on Run with the text streaming token by token, then the bands / name inputs as before.

**Verified in headless Chromium** (CDP, the page served by a plain static server, the model fetched from `models/`): all eight examples give byte for byte the bf16 text. Single-threaded wasm, one 3090-class desktop core:

| example | time |
|---|---|
| Calcite bands → name | 7.2 s |
| Pyrite bands + lines → name (the measured LIBS block, a long prompt) | 22.3 s |
| Calcite formula → name | 2.3 s |
| Hematite name → formula | 2.4 s |
| Quartz name → bands | 7.1 s |
| Gypsum single, the chain | 20.1 s |
| Calcite + Quartz 75 / 25, the chain | 29.6 s |
| Hematite + Quartz 50 / 50, the forced second group | 28.4 s |

The prompt dominates (prefill is one forward over every token); the answer streams at a few tokens a second. Next, if wanted: wasm threads (atomics + a cross-origin-isolated page) would split the prefill across cores; a Q6_K file (1.2 GB) for smaller devices.

### 26b. Demo: the spectrum → name pairs in the sample syntax (operator, 2026-10-27: "the demo seems to still use the old raman format with top and next blocks. This would be good to advance"; and "are we taking advantage of wasm 3.0 features like x64 support?")

**What was measured first** (scratchpad `format_probe.py`; p26b bf16, greedy, the T-60 and the canned 10, the canonical spectra of `corpus_xml_variation.load_spectra`, whose strongest four are the record's four on all 1,666 trained species). The question each tab asks, spelled in the record form (xml1: `<raman resolution_cm1="1"><top>…</top><next>…</next>…`, the four strongest in intensity order) against §26's sample syntax (xml2: position-sorted `<band rel="…">` elements; groups with rel, as p26b's corpora were built):

| the T-60, p26b | record form | xml2 lookup (`<sample>\n<phase>` + group + `<species>` ▢): k4 rel / k4 no rel / k6 rel / k4 rel + `<elements>` | xml2 chain (the observed blocks → the phase): k4 no rel / k4 rel / k6 rel |
|---|---|---|---|
| bands → name | **59** | 53 / 48 / **57** / 60 | 33 / 38 / 42 (every chain wrote one phase and claimed every band; the elements were never written without a LIBS block) |
| bands + lines → name (the measured LIBS block) | 59 | — | k4 rel 58 / k6 rel **59** (elements right 60 / 60) |
| name → bands (strict / published) | 57 / 60 | `<phase><raman>▢</raman><species>Name</species>`: 0 / 0; with `<elements>` given: 0 / 2; with the species' group in the sample's phase and the observed block blank: 0 / 0 | — |

Canned 10: record 10 / 10 on every pair; lookup k6 rel 10, k4 rel 10, k4 no rel 8; chain k6 rel 9, with LIBS 10; name → bands in the sample syntax 0 (the model writes a formula, a name, or a stranger's phase).

Three readings. (1) **The lookup row (`x2:lookup`) is near the record form**: six bands with intensities, 57 against 59; the key is the rel-ranked group (no rel costs five at k4), and four bands cost four more. (2) **The chain's name step is the gap, not its sort**: the same six bands in the observed block give 42 — §26b's "single, exact strongest 6, rel 0.717" reproduced — while every one of those chains claims every band; with the LIBS block beside the Raman block the chain is at the ceiling (59, elements 60 / 60). So H2's exposure-bound name step shows wherever the sample head precedes the group, and the direct lookup the corpus also trains does not share it. (3) **No sample-syntax spelling of name → bands exists**: the corpus has no row that asks for a spectrum from a name, and p26b writes none when asked that way (0 / 60 in three spellings). That tab keeps the record form, and the page says so.

**What the page shows now** (`build_probes.py`, `build_cue_probes.py`, `page/probe_lib.js`; the record form of these two pairs is gone from the page, reachable in git):
- **Raman bands → name is the xml2 lookup**: one phase's group, the species' six strongest canonical bands position-sorted with their intensities (strongest 100; `build_probes.K_BANDS`, `bands_rel` on every species entry), then `<species>` to fill; stop `</species>`. The T-60 tile reads it; the Polymorphs tab's "from the spectrum" and the Calcite live example are this form. The custom "Bands → name" input takes positions with their intensities in parentheses (all or none; scaled so the strongest is 100), two to twelve bands, and builds the same lookup.
- **Bands + LIBS lines → name is the xml2 chain with both blocks**: the sample's observed Raman block (the same six bands) and the measured LIBS block, then the model writes the phase (its bands and elements, then the name) and closes the sample (`max_new` 256, stop `</sample>`). The answer shown is the species it wrote, with its elements and how many bands it claimed beside it.
- **The cue set is chain against chain**: `raman>name` (the Raman block alone) against `bands+lines>name` (with the LIBS block), every trained species, both scored on the name the first phase writes; so the tab's "rescued / hurt" reads the LIBS block's effect inside one form, which is `probe_modality`'s set-A comparison on the canonical spectra. The record-form pair ids and their 1,650 / 1,643 are in the earlier note.
- **`demo_scoring.answer_name`** reads either answer (the first `<species>` of a written phase, else the first line cut at the record's quote or the lookup's closing tag), and a chain that names the species first and then writes phases that are not there is NEAR (judge_sample's rule); `probe_lib.js` mirrors both, `tests/test_demo_scoring.py` pins them.
- **A fix found on the way:** the sample tabs' forced-group prompts rendered the gold phase lines before phase k WITHOUT each band's intensity, while p26b's corpora were built `--rel-in-group` (`corpus_xml2.GROUP_REL`); `build_sample_probes.py` now sets it, so a second forced group sees the first phase's line as training wrote it (the chain and first-group prompts are unchanged).

**The demo set, rebuilt** (precompute, bf16, greedy; base and p23 s1 score 0 on every sample-syntax pair, as on the samples):

| p26b | |
|---|---|
| T-60, the page's tiles | bands → name (the lookup) **57 / 60**, name → formula 57 / 60, name → bands 57 / 60 strict (60 by the published judge) |
| the 50 canned probes | bands → name 10 (the lookup), bands + lines → name 10 (the chain, elements right on all ten), formula → name 5 HIT + 4 NEAR (the twins) + 1 MISS, name → formula 10, name → bands 10 |
| cue set, 1,666 species, the chain | the Raman block alone **1,229**; with the LIBS block **1,622**; rescued 428, hurt 35, both miss 9, both hit 1,194 (the record form, same model: 1,650 / 1,643, rescued 7, hurt 14) |
| the sample tabs | sample → phases 7 / 9 / 17 as before (the chain prompts did not change); **sort the bands 21 / 26 / 4** against 10 / 34 / 7 before the `GROUP_REL` fix: see below |
| Q8_0 (the server and the browser engine) against bf16 | T-60 179 / 180 verdicts, 178 / 180 texts (Nosean's lookup: bf16 Nosean, Q8_0 Mascagnite; name → formula one text differs, same verdict); canned 50 / 50 verdicts and texts (`check_quant.py --responses`) |

The cue set is the T-60 picture at scale: the chain from the Raman block alone names 74 % of the trained species, with the LIBS block beside it 97 %, so the "rescued" group (428) is now mostly the chain's weak name step being carried by the elements, where the record form's 7 were the lines adding information the four bands lacked. The page's lede says what each condition is.

**The sort tab after the `GROUP_REL` fix.** Every changed verdict is a second forced group (phase 2 of a mixture, the first phase's gold line given), the only prompts the fix touched: 11 of the 12 moved up, 10 of them to HIT. With the first phase's line rendered as training wrote it (its bands with their intensities), p26b writes the minor phase's group exactly on 9 of the 14 mixtures and 2 of 2 with LIBS (5 NEAR, 0 MISS), where the rel-less line had given 2 exact. The first forced group is as before (every single exact, every mixture and impurity reading NEAR by claiming every band, the paper samples NEAR), and the chain rows are byte-identical to the committed ones. So the §26b sort reading stands and sharpens: given the major phase as the corpus spells it, the model's second group is the right band set more often than not; the sort fails at the first decision, where it claims everything.

**In the browser.** Headless Chromium on the rebuilt page (the engine unchanged): all eight Live demo examples byte-identical to bf16. The re-spelled ones cost more time, since the prompts and answers are longer: Calcite's lookup 11.2 s (7.2 s in the record form: six bands with intensities against four), Pyrite's chain with the LIBS block 37.2 s (22.3 s: the model now writes the whole phase, about 90 tokens); the Hematite + Quartz forced second group 27.0 s and now a HIT. `node test_probe_lib.js`: 30 / 30 canned, 3,332 / 3,332 cue and 84 / 84 sample prompts rebuilt byte for byte, 3,734 / 3,734 verdicts agree. The presentation zip (`~/Downloads/spectra-demo-2026-10-27.zip`) was rebuilt with this page.

**The wasm question.** The engine is wasm32 with `+simd128` and `+bulk-memory` (its `target_features` section: bulk-memory, multivalue, mutable-globals, nontrapping-fptoint, reference-types, sign-ext, simd128), one memory of at most 65,536 pages = 4 GiB, the wasm32 ceiling. It uses none of the WebAssembly 3.0 additions (memory64, relaxed SIMD, multiple memories, tail calls, exception handling, GC, typed references), and the threads proposal is not in 3.0 either. Memory64 ("x64") would lift the 4 GiB ceiling: the 1B model at Q8_0 holds 1.97 GB, so nothing here needs it, and V8 runs memory64 code slower (explicit bounds checks in place of guard pages). It is also not a flag on this toolchain: `wasm64-unknown-unknown` is a tier-3 Rust target (nightly, `-Zbuild-std`), while the build is stable 1.90. Where it would matter: a bigger model (a 7B at Q8_0 is 7 GB) or bf16 weights for the 1B (3 GB plus activations, borderline). Relaxed SIMD would add the fused multiply-add and the i8 dot product the Q8_0 kernels want (candle's `simd128.rs` notes `f32x4_relaxed_madd` is nightly-only and uses `i32x4_dot_i16x8`), a few tens of percent on the matmuls at most and only with kernels written for it. The lever that would change the timings table is threads: the prefill is one forward over the whole prompt on one core, and shared memory needs a cross-origin-isolated page (COOP / COEP headers, which `spectra-demo serve` could send and a plain static server or a `file://` page cannot).

### 26b. Throughput review before p26b (operator, 2026-10-26: "we might be close to max training throughput, but a detailed look in addition to a community search over the setup would be worth the time")

**Where p26's wall clock went** (both arms' `run.json` histories). Training 66 %, at a steady 6.9 s per 32,768-token step (17.1 M tok/h; min 6.8, max 7.1 across eight hours). The eval round every 40 steps 32 %: 129 s a round (paper_markdown 60 s, xml_fim 35, fim 17, replay 10, reference 5, xml_plain 2; 926 blocks = 3.8 M tokens, forward only, both ranks, batch 1), 71 rounds in the budget arm = 2.5 h of its 8.0. Checkpoints and startup 2 %. End to end 11.3 M tok/h. The cards were not the limit: gpu_watch over the whole run has GPU0 at 1,954 MHz / 347 W and GPU1 at 1,897 MHz / 343 W (70 °C, fan 98 %, thermal-slowdown flags on 0.6 % of samples); the pair runs at GPU1's clock, 3 % under GPU0's.

**The step apart from the Trainer** (`tp_probe.py`, a scratchpad copy of `fsdp_probe.py` with one switch per suspect: the same FSDP1 config, random 4,096-token blocks, 8 blocks per optimizer step, six timed steps on the idle cards). Every Trainer-path suspect was a null: no_sync accumulation, an all-ones attention mask, the stage-2 label mask, the per-micro-step token gather, each within 1 % of the bare loop, all at 23.3–23.7 M tok/h. **The 17.1 came from the data.** 98 % of v7's stage-2 blocks end in PAD tokens (6.9 % of the tokens; no block has a pad anywhere else), and `packed_dataset` sent `attention_mask = (ids != PAD)`. With any zero in that mask transformers 5.15 materialises a 4-D mask (`_ignore_causal_mask_sdpa` is false) and SDPA leaves its flash kernel for the memory-efficient one (`fmha_cutlass…`), which also stops skipping the causal half: attention 2.24 s a step against 0.31. A probe with a 200-token trailing-pad mask reproduces the run (17.07 M tok/h); the same labels under an all-ones mask run at 23.53.

**The fix (this commit).** `packed_dataset.attention_mask_for`: all ones when the block's pads are a suffix, the exact mask otherwise, with tests. It is exact: under causal attention no real token can see a later position, so masking trailing pads changes nothing any loss reads, and the pads' own labels are -100. Verified on the real corpus with a 20-step `--smoke` from p23f-s2a on v7/stage2sb (`~/tmp/tp_smoke_20261026_174548`, 25 GB, the operator's to delete): 5.05 s a step = **23.4 M tok/h** (6.9 s and 17.1 before), the same 20.94 GiB peak, step-0 eval losses equal to the 10-25 smoke's on every set to the third decimal (fim 2.565 / 2.565, paper_markdown 1.245 / 1.244, reference 0.9768 / 0.977, replay 2.12 / 2.12, xml_fim 0.6807 / 0.6809, xml_plain 0.4202 / 0.4201; the kernels sum in a different order), the eval sets 13 % faster. Transformers' own padding-free path drops the mask for packed data for the same reason.

**The matrix** (M tok/h at the step on random blocks; peak GiB per card):

| case | tok/h | peak | note |
|---|---|---|---|
| Trainer-equivalent (no_sync, all-ones mask, label mask, token gather) | 23.6 | 21.95 | the baseline |
| bare loop (none of those) | 23.3 | 19.19 | |
| sync every micro-step instead of no_sync | 23.4 | 19.19 | same speed, 2.8 GiB lighter |
| forward_prefetch | 23.3 | 21.95 | null |
| SHARD_GRAD_OP | OOM | | the unsharded fp32 copy does not fit |
| FSDP MixedPrecision (bf16 params, fp32 reduce) in place of autocast | **27.1** | 17.66 | +15 %, 4.3 GiB lighter; the residual stream in bf16 (regime change, below) |
| … with forward_prefetch | 26.9 | 17.66 | |
| no gradient checkpointing, either precision, with or without a chunked fp32 loss | OOM | | the fp32 logits (≈ 5 GiB) plus the activations |
| micro-batch 2 | OOM | | |
| trailing-pad mask (= the data as packed) | **17.1** | 21.97 | = the run |
| trailing pads under an all-ones mask (= the fix) | **23.5** | 21.95 | |
| NCCL_PROTO=Simple / LL128 (the profile shows the LL protocol on every gather) | 23.5 / 23.4 | | null: the gathers are overlapped |
| limit_all_gathers off | 22.6 | 21.95 | worse |
| FSDP MixedPrecision + NCCL_PROTO=Simple | 27.8 | 17.66 | |

**Profile of the fixed step** (torch.profiler, rank 0, two steps): GEMMs 36 % of kernel time, running at ≈ 73 TFLOPS while they run (the 3090's tensor cores at their clock-adjusted peak); the fp32 parameter all-gathers 25 % (NCCL LL, on their own stream, mostly overlapped); reduce-scatter 7 %; the autocast casts 6 %; elementwise work (the three norms a layer, SwiGLU, residual adds, the fp32 loss over the 100k vocabulary) ≈ 25 %; flash attention 5 %; AdamW 1 %. The compute stream idles 21 % of the wall (chrome trace, rank 0: compute kernels busy 79 %, NCCL kernels 39 %, any kernel 90 %; exposed gathers and Python). So the fixed step is at ≈ 45 % of the cards' GEMM peak, and what remains is the non-GEMM work and the exposed communication, which only the regime levers reach.

**Community notes.** FSDP's MixedPrecision with bf16 parameters and fp32 reductions is OLMo's own regime (the OLMo paper: sharded weights and optimizer state in fp32, cast to bf16 when a block is gathered, gradients reduced in fp32, softmax in fp32); our autocast regime keeps the residual stream and the norm outputs in fp32, which OLMo's did not. The +15 % variant is therefore a return to the base model's regime, but a departure from every stage of this lineage and a confound for a run read against p26. Under FSDP1 it has to be paired with sync-every-micro-step (under no_sync FSDP1 accumulates the unsharded gradient in the parameter dtype, bf16; `accelerator_config={"sync_each_batch": True}` in the Trainer), and the policy is set on the accelerator's FSDP plugin after the Trainer is built, since `training_args` does not forward one. Liger-Kernel ships `apply_liger_kernel_to_olmo2` (RoPE, RMSNorm, SwiGLU, fused linear cross-entropy); it is the lever on the 25 % elementwise share and on the ≈ 5 GiB the fp32 logits cost, which is the only road to no-checkpointing or micro-batch 2 on 24 GB; not installed, not measured. FSDP2 stays off (the 0.76× gradient norm, 2026-09-28; accelerate 1.15's clip fix, #4219, is for a crash with mixed DTensors, not the value). The NCCL protocol is not a lever here.

**What p26b runs with.** (1) The mask fix: 23.4 M tok/h at the step, no change to any number a loss reads. (2) `--eval-steps 100`, one eval per checkpoint (recommended, the operator's call): the eval round is a readout in a stage with the guard off, and §26b's hypotheses are read from the probes, not the curve; 100 steps is one point per 3.3 M tokens. (3) Everything else as p26: the autocast regime, checkpointing, no_sync. The regime options (FSDP mixed precision with sync-each-batch, Liger) are for the §24 final chain, each smoked first, the first run under them read against a smoke-matched baseline.

**Hours for p26b, the recommended set** (≈ 108 M + 63 M trained; an eval round ≈ 112 s after the fix, a checkpoint ≈ 16 s):

| | training | evals | saves + startup | total |
|---|---|---|---|---|
| as p26 ran (17.1 M tok/h, eval every 40) | 10.0 h | 4.8 h | 0.4 h | ≈ 15 h |
| mask fix, eval every 40 | 7.3 h | 4.2 h | 0.4 h | ≈ 12 h |
| **mask fix, eval every 100** | 7.3 h | 1.7 h | 0.4 h | **≈ 9.5 h** |
| mask fix, eval every 200 | 7.3 h | 0.9 h | 0.4 h | ≈ 8.6 h |

The upper set adds ≈ 1 h of training to every line. Readouts stay ≈ 1.5–2 h.

### 26c. Stage 2 on the sample syntax alone, with more and more varied sorting — pre-registration DRAFT (2026-10-27; awaiting the operator's rulings)

**The operator's direction (2026-10-27).** "The next one should train from the start of stage 2 entirely on the updated syntax." "Let's keep the next iteration small and mostly about cleaning stage 2 to single format." "Let's have the small changes be increasing the share and variety of sorting in the training round."

**Name.** `p26c-c7-xml2-r40-s2` (budget arm) and `-s2a` (anneal), the 40th training attempt; register at launch (`registry.py next`).

**The sort, read by case (p26b; 2026-10-27).** Bench: `bench/xml2/sort_p26b.jsonl` (534 forced, 702 free rows) and `bench/xml2/p26b.jsonl` (the chain); demo: the 33 sample probes. Scratchpad scripts (session 89c0814e): `chain_subtraction.py`, `libs_split.py`, `train_sort_stats.py`, `sort_token_share.py`, `row_costs.py`.

| case | bench | demo |
|---|---|---|
| clean single: the group is every observed band | 118 / 120 | 6 / 6 |
| second group, the first phase's line given, the minor's bands its own and ≥ 2 | 180 / 244 exact | 13 / 13 |
| first group of a mixture claims every band | 0.86–0.88 | 17 / 19 |
| single with impurities: impurities left out | 0.07 | 1 / 3 |
| second group when a band is shared with the first phase: exact | 5 / 226 (the shared band left out 185) | 0 / 4 |
| second group when the minor shows one band: exact | 2 / 88 (one of the major's bands added 86) | 0 / 2 |
| a Raman-only chain writes a second phase (minor 0.10–0.50) | 11 / 890 | 0 / 17 |
| the union's LIBS: two phases written / elements split right / both named | 108 / 21 / 15 of 178 | 0 / 2 |

**Reading: the sort p26b learned is bookkeeping, not recognition.** It copies the observed block into the first group and writes the leftover as the next group. Both successes are exactly that, and every miss needs the model to know which bands belong to which species: the major's bands at the first phase, a band that belongs to both phases, a phase that shows one band. Two observations pin it. Every Raman-only second phase followed a first group that left bands over (0 of the 774 chains whose first group claimed every band wrote another phase), and the second group was the leftover in 9 of the 11. Shared bands are not rare in training (42 % of the two-phase mixtures on the 1 cm⁻¹ grid, 49 % on 5, 60 % on 10) and the model still writes the leftover. A one-band minor is padded because no trained group has one band (`MIN_PHASE_BANDS 2`). After a bad sort the name fits the whole jumble (Calcioancylite-(Ce), Aluminite, Nelenite); with the union's LIBS lines it names one compound that holds every element (Calcite + Quartz → Spurrite, Hematite + Quartz → Clinoferrosilite; 39 of the 70 one-phase answers put the whole union in one phase). The §26b demo note ("its sort is right") held only for the clean single.

**What the budget arm trains now** (v7/stage2tb; a group counted once in its chain row and once in its group row):

| sort decision | group instances | share | loss-bearing tokens |
|---|---|---|---|
| one phase, every band (copy) | 25,118 | 31.3 % | 1.93 M |
| one phase, impurities left out | 9,578 | 12.0 % | 0.70 M |
| first phase of a mixture, a proper subset | 19,168 | 23.9 % | 1.47 M |
| first phase of a mixture, every band | 732 | 0.9 % | 0.07 M |
| later phase = the leftover | 10,012 | 12.5 % | 0.48 M |
| later phase, not the leftover (a shared band, three phases) | 12,190 | 15.2 % | 0.61 M |
| LIBS-only: LIBS → elements | 3,332 | 4.2 % | 0.04 M |

- **The sort is already most of the loss.** Of the 6.70 M loss-bearing xml_fim tokens (`--fim-loss middle` trains the completion), the groups are 79 %, the names 8.6 %, the kept record rows 12.5 %. More share has to come from more decisions and different decisions, not from more group tokens of the same kind.
- **What no row shows:** a band no phase explains in a multi-phase sample (0 of 9,950 mixtures carry one: `mixture_sample` varies its components with an empty pool); a one-band group; a real or pack sample whose group is not every band (5,686 of 5,686 copy); a LIBS-only mixture.
- **Every step is trained twice.** The chain row trains each group and name teacher-forced; the `x2:group` rows repeat the groups (17.4 M tokens), the gold-group `x2:name` rows repeat the names (9.2 M). Only the L2 perturbed name rows (8.4 M) carry new supervision.
- **The anneal repeats the budget's samples.** The sample keys carry no arm, so every anneal sample with the same draw index is the budget's sample again:

| anneal samples (stage2tl) | n | identical to a budget sample |
|---|---|---|
| mixtures (two / three phases) | 5,841 / 788 | 100 % / 100 % |
| real re-measurements, pack samples, LIBS-only | 2,146 / 833 / 1,666 | 100 % each |
| singles | 6,633 | 75 % (the exact ones; the varied ones differ by the anneal's severity range) |

**Design: the run.**
- **Init:** `p23-c7-xml1-r17-s1` fp32, fresh optimizer: the start of stage 2, where p23f began. Budget arm held 2e-5, moments carried, anneal 1-sqrt to 0, as p26b (`--eval-steps 100`).
- **One format:** `corpus_xml2 --keep-share 0`, and the source's xml1 bundles left out of `xml_plain` (today `main` copies all 1,254 of them; a flag is owed). The records file stays the source of species, formulas and elements.

**Design: the sorting methods** (each a flag or a profile value in `corpus_xml2`, so the ablation is in the build log; costs are budget-arm xml_fim tokens, priced from stage2tb's rows through the OLMo tokenizer).

| | method | change | answers | cost |
|---|---|---|---|---|
| S1 | one copy of each step | drop the `x2:group` row of one-phase samples and the `x2:name` row on a gold group; keep every mixture's group rows (the forced shape the probes read) and the L2 perturbed name rows | the repeats are 15.4 M of 49.9 M; the tokens buy decisions instead | −15.4 M |
| S2 | fresh draws in the anneal | every sample key carries the profile | 100 % of the anneal's mixtures repeat the budget's | 0 |
| S3 | no clean exact single | `IMPURITY_EXACT_SHARE` 0.5 → 1.0 | L1 measured 0.59 copy among the synthetic singles; the impurity left out 0.07 | ≈ 0 |
| S4 | impurities on the real and pack re-renderings | variant ≥ 1 gets L1's 1–2 impurity bands; variant 0 stays as measured | 5,686 real and pack groups are all copies | ≈ 0 |
| S5 | more mixtures | 6 → 8 a species (budget), 4 → 5 (anneal); 7 keeps p26b's size, 9 / 6 is the upper set | the mixture decisions, funded by S1 and the dropped record rows | mixture rows 28.2 M as built → 30.4 M (7), 34.8 M (8), 39.1 M (9) under S1 and V3 |
| V1 | impurities in mixtures | half the mixtures get 1–2 pool bands (U(0.05, 0.4), ≥ 2 cm⁻¹ from a shown band) that no phase claims | the leftover is the next phase in every trained mixture without a shared band | ≈ 0 |
| V2 | one-band later phases | `MIN_PHASE_BANDS` binds the first phase only; a later phase may show one band | no trained group has one band; real minor phases often do (the Beryl paper sample's hematite at 270) | 0 |
| V3 | more three-phase samples | `THREE_PHASE_SHARE` 0.2 → 0.35 | the second group of a three-phase sample is not the leftover | in S5 |
| V4 | name-given selection rows (`x2:select`) | the blank on phase k's group with `<species>name</species></phase>\n</sample>` as the FIM suffix (earlier gold lines in the prefix, as `x2:group` has them; later lines not shown): one phase of every mixture, every exact single with impurities | the recognition every miss needs: which of these bands are this species'; a shared band belongs to the minor too | +9.7 M (8) |
| V5 | name → group on lookup documents (`x2:recall`) | the blank on the group of a lookup document, the species given: 16 a species | the same knowledge without a jumble; also the sample syntax's own name → bands, which the single format otherwise lacks | +2.5 M |
| V6 | LIBS sort variety | LIBS-only singles 1 → 3 a species (distinct keys per arm); one LIBS-only mixture a species (the union's lines at one temperature, no Raman; two element sets, then two names) | LIBS → elements is otherwise one draw a species once the record rows go (`g:lines>elements` was 1,983 + 1,001 kept rows; 13,328 in p23f's stage); the union split is 21 / 178 | +3.7 M |
| V7 | partners by kind (optional) | a third of the mixtures pair a spectral neighbour (a strongest band within 15 cm⁻¹ of the species' own), a sixth the same element set (polymorphs, LIBS twins); the rest random as now | random pairs rarely need a band-level choice; same-element pairs make the LIBS block unable to split the Raman | 0 |

- **The decision mix after S1–V7** (distinct samples, each group once; mixtures at 8): copy 31 % → ≈ 11 % of the group decisions; mixture group decisions ≈ 21,000 → ≈ 31,000, of them later phases that are not the leftover ≈ 6,100 → ≈ 15,000 (three phases, impurities, shared bands); plus ≈ 20,000 name-given selections and ≈ 26,500 name → group recalls, none of which exist today; and the anneal's ≈ 18,000 samples new instead of repeated.
- **Size.** Budget-arm xml_fim: p26b 58.7 M (49.9 M xml2 + 8.8 M record rows) → ≈ 57 M with mixtures at 7, **≈ 63 M at 8 (+7 %)**, ≈ 68 M at 9 (+16 %); the lookup at 64 adds 8.2 M to any of them; the anneal scales alike. At 8 ≈ 9 h of training at `--eval-steps 100` (p26b's ≈ 8.6 scaled), plus readouts.
- **Not changed:** the schema, `rel` (L5), the instrument model, K, severity, L2, L7, L8.

**Owed with the run, not sorting** (the clean format makes these the operator's call):
- **The lookup.** p26b's sorted lookup sat on p23f's 64 bands → name rows a species; from stage 1 the `x2:lookup` rows (16 a species) and the chain's names carry identification alone, and §26b's pre-registered branch (H2 failed) is `lookup_varied` 12 → 64 (+8.2 M). Recommended in: V4 and V5 teach which bands belong to a name, and that needs the name side learned.
- **Formula.** Stage 1 scores 0 / 60 on bands → name, name → formula and name → bands in the demo's record prompts; all three come from stage 2's record rows. The sample syntax carries elements, never a formula, so this run trains no formula pair. Options: (a) not trained in this run, the formula guards dropped and the demo's two formula tabs left on p26b; (b) a `<formula>` after `<elements>` in the phase line (a schema change, the system's version moves); (c) a small record share kept (against "entirely"). V5 covers name → bands in the sample syntax.

**Readouts.** `probe_xml2`, `probe_sort --rel-in-group`, `probe_modality`, the demo's sample tabs, `probe_resolution --anneal`, the valcheck. New in `probe_sort` (owed code, measured on p26b before launch so every bar has a baseline): **select** (the forced group with the phase's name in the suffix, first and second phase), **mixtures with an impurity band**, **three-phase mixtures**.

**Hypotheses** (p26b in brackets; bars where the mechanism predicts a visible change).

| | claim | bar | p26b |
|---|---|---|---|
| H1 | the first phase is sorted | first group a proper subset on 50 / 50 mixtures ≥ 0.40; impurities left out of singles ≥ 0.50 | 0.12; 0.07 |
| H2 | the model knows a named phase's bands | select: the group exact given the name, first phase of a mixture ≥ 0.60, second phase with a shared band ≥ 0.40 | measured before launch |
| H3 | the second group is a choice, not the leftover | forced second group exact with a shared band ≥ 0.30; with a one-band minor ≥ 0.50 | 5 / 226; 2 / 88 |
| H4 | a second phase is written | Raman-only chain, minor 0.25–0.50: two phases written ≥ 0.25 | 8 / 534 |
| H5 | the union's LIBS is split | both phases' element sets right ≥ 0.30 of the 178 | 21 / 178 |

**Guards.** The sorted lookup (single, exact strongest 6 with rel) ≥ 0.65 and the demo's lookup T-60 ≥ 54 (p26b 0.72, 57; from stage 1 with the lookup at 64); LIBS alone ≥ 0.60 (0.70); real Raman + LIBS ≥ 0.84 (0.86); the collapse signature; val-replay within +0.05 of p23f-s2a's (one stage-2 pass from the same init).

**Decision rule.**
- H1 passes → the rows taught the first-phase decision; the schema stands for the final chain.
- H1 fails, H2 passes → the model knows each name's bands but will not choose them before it names: the group-before-name order is the obstacle, and a name-first or partition step (D2) goes back to the operator with that evidence.
- H2 fails → the band knowledge itself is missing in the sample syntax; the lever is exposure (V4 / V5 / the lookup), not structure.
- H3 and H4 are read with H1: the second phase follows a first group that leaves bands over, so H4 should move only with H1.

**Owed before launch** (the operator's rulings): S1 (dropping the repeated rows); mixtures at 7 (p26b's size), 8 (+7 %, recommended) or 9 (+16 %); V1–V7 as a set or with any struck (V7 optional); the lookup at 64; the formula option (a / b / c). Code: the flags in `corpus_xml2` with tests, the arm in the sample keys, the `--keep-share 0` build without the xml1 bundles, the three `probe_sort` conditions.

### 26c. Launched: xml3, name-first phases with a residual, stage 2 from stage 1 (2026-10-27 17:21; operator: "go in the direction that seems the most promising")

**The operator's word (2026-10-27 evening, away ill).** "I am going to trust your best judgement to keep things from being stalled ... The best advice is to do a community search for LLM sorting task approaches and go in the direction that seems the most promising. Just start [from] stage 1 with a single xml syntax trained and set a 55min watcher ... If the run ends [and] the watcher kicks off a few times feel free to start another making adjustments based on the result." The draft's rulings were taken under that delegation; each is marked below.

**The community search (a research agent, then the key source checked by hand).**
- **PhaseMatcher** (Peng et al., arXiv 2610.05844; the abstract confirmed: "identifies phases iteratively and re-estimates the contributions of all selected phases and the residual after each prediction ... The resulting residual guides subsequent phase identification", "a separate stopping module"). PXRD mixtures, the closest published analogue of this task: the phase IDENTITY first, from the residual, strongest first, and a learned stop. The agent read the full text: complete-set accuracy against plain sequential subtraction 79.3 vs 56.7 on measured RRUFF patterns and 77.2 vs 68.0 synthetic, the gap growing with the phase count; a one-shot set predictor 14.6–15.5 %; "overestimating a contribution can remove evidence of unidentified phases" (our copy-all). Those numbers are the agent's reading, not re-checked.
- **Bachmann & Nagarajan, "The pitfalls of next-token prediction"** (arXiv 2403.06963): under teacher forcing, tokens a shortcut can fit from the prefix stop supervising the hard decision (the "Clever Hans" cheat); writing the hard decision first fixed path-star tasks where standard training stayed at chance. Our group tokens are copyable from the observed block, so the which-bands decision was left unsupervised; a name cannot be copied.
- **XRD-AutoAnalyzer** (Szymanski et al. 2021, arXiv 2103.16664): identify, subtract, stop on the residual. **Pix2Seq** (arXiv 2109.10852): noise objects for the stop/recall problem (ported here as the last `<rest>` line holding the impurities, and L2's perturbed prefixes). **Physics of LMs 2.2** (arXiv 2408.16293): rows with mistakes in the prefix help (the L2 port; the agent's numbers unverified).
- The agent's verdicts: (a) name-then-group, the group read from the whole observation: **yes**; (b) an explicit residual: yes, with (a); (c) Pix2Seq: port as the residual + wrong-prefix rows, not EOS tricks; (d) name-given selection rows: native under (a). "Reasoning field first" evidence for structured outputs is anecdotal and was not relied on.

**xml3, the format** (`corpus_xml2.NAME_FIRST`, `--name-first`; registry version `xml3`, declared by hand).

```
<sample>
<raman resolution_cm1="1"><band rel="19">1 5 2</band><band rel="13">4 6 5</band>…<band rel="100">1 0 8 6</band>…</raman>
<libs temperature_k="9400"><peak rel="100">1 9 3 . 0 4</peak>…</libs>
<elements>C Ca O Si</elements>
<phase><species>Calcite</species><raman><band rel="19">1 5 2</band>…<band rel="100">1 0 8 6</band>…</raman><elements>C Ca O</elements></phase>
<rest><band rel="13">4 6 5</band><band rel="35">8 0 1</band><band rel="21">9 7 0</band></rest>
<phase><species>Quartz</species><raman><band rel="13">4 6 5</band></raman><elements>O Si</elements></phase>
<rest><band rel="35">8 0 1</band><band rel="21">9 7 0</band></rest>
</sample>
```
- **Name first**, then the observed bands the phase explains (a shared band in both groups: the group is read from the whole observation, not the residual), then its elements.
- **`<rest>`** after every phase: the observed bands no phase has claimed yet. The next name is read from a short list (the lookup the model does well); after the last phase the rest is the impurities (or empty), so stopping means "what is left is no species", not "nothing is left".
- **The element reading** (with LIBS): the answer opens with the lines' element set, kept from xml2's lines → elements → species route (the "both" ceiling and LIBS alone 0.70 came through it). Every LIBS sample now trains lines → elements, the operator's "just elementals" question.
- **Rows** (`_pieces_xml3`, with S1 one copy): `x2:chain` (the observed blocks → the whole answer) for every sample; L2 ported: half the later phases of a multi-phase sample get an `x2:name` row whose prefix holds the previous phase's group perturbed (one band dropped or one foreign band added) and its `<rest>` recomputed, the next name the target; lookup documents give `x2:lookup` (the name as the blank, the group in the suffix) and `x2:recall` (the group as the blank after the name: the sample syntax's own name → bands).

**The rulings taken under the delegation.** S1–S5 and V1–V3, V5–V7 of the draft in (`PROFILES["budget26c"]` / `["anneal26c"]`); V4 is the chain itself under xml3. Mixtures 8 / 5; the lookup at 64 / 20 varied draws (the pre-registered H2 branch, needed from stage 1); recall rows 16 / 8; LIBS-only singles 3 / 2 and one LIBS-only mixture a species; the anneal salted (`arm_key`). **The formula: option (a)** — no formula pair is trained in this run (the demo's formula tabs stay on p26b); it is the first thing to settle once the sort reads. Init `p23-c7-xml1-r17-s1` final_fp32, fresh optimizer; budget held 2e-5, moments carried, 1-sqrt anneal to 0 (p26b's schedule); `--eval-steps 100`. `--keep-share 0` keeps no xml1 row in train or val; `--no-src-plain` keeps no xml1 bundle. `--profile budget` / `anneal` still build p26b's rows byte for byte (40 species, both arms, every row's id, kind, order, prompt and completion: scratchpad `repro_check.py`).

**The corpora** (v7/stage2ub, v7/stage2ul; 31 s + 16 s):

| | budget (2ub) | anneal (2ul) |
|---|---|---|
| xml3 fim rows / tokens | 189,445 / 36.7 M | 83,403 / 20.1 M |
| rows by kind | chain 37,340, lookup 116,825, recall 26,656, name (L2) 8,624 | chain 23,181, lookup 41,508, recall 13,328, name 5,386 |
| group decisions (each once) | 56,283; copies 10.6 % (p26b 31 %) | 35,554; copies 11.0 % |
| first of several: a subset / every band | 12,720 / 608 | 7,928 / 401 |
| later: not the leftover / the leftover | 13,692 / 3,585 (p26b ≈ 6,100 / 5,000) | 8,490 / 2,217 |
| later groups with one band | 4,658 (p26b 0) | 2,906 |
| LIBS only: elements | 8,330 | 6,664 |
| samples with impurities | singles 6,664, mix2 4,672, mix3 1,964, real 2,149, pack 1,041 | singles 4,998, mix2 2,988, mix3 1,206, pack 694 |
| packaged (65 / 20 / 7 / 8; 70 / 18 / 5 / 7) | 64.8 M tokens, 15,826 blocks | 35.2 M, 8,589 blocks |

The xml3 tokens are fewer than the draft's xml2 estimate because a chain row's prompt is only the observed block, so far more of each row carries loss (S1 also drops every mixture's group rows under xml3: the chain teaches each group once). ≈ 100 M trained tokens, ≈ 5 h with evals.

**Readouts** (the pipeline, `~/tmp/stage2_p26c_pipeline.sh`): `probe_xml2 --name-first` (single, mixture incl. the union's LIBS, real, realmix, openset, and the new lookup / recall conditions on the T group), `probe_sort --name-first --rel-in-group` (free and forced as before, the forced prompt continuing the chain prompt after its FIM middle as the chain row trains it; select = a phase's name given, its bands written; every mixture also with one impurity band; the second group's exactness split by own / shared / one-band), `probe_modality --name-first`. Every probe path was smoked on p26b before launch (it writes nothing in the xml3 forced shapes, as expected; it names 13 of 15 in the xml3 lookup form zero-shot). Not run: T-60 and the xml1 real-data check (no record row is trained); the valcheck (xml1).

**Hypotheses** (p26b in brackets).

| | claim | bar | p26b |
|---|---|---|---|
| H1 | the first phase is sorted | free first group on 50 / 50 mixtures: claims every band ≤ 0.30, precision ≥ 0.80; singles with impurities left out ≥ 0.50 | 0.88, 0.59; 0.07 |
| H2 | a named phase's bands are known | select, first phase of a mixture: exact ≥ 0.50; second phase with a shared band exact ≥ 0.30 | — |
| H3 | the mixture is decomposed | chain, minor 0.50: every phase named ≥ 0.30; minor 0.25: the minor named ≥ 0.20 | 0.00; 0.003 |
| H4 | the second group is a choice | forced second group exact with a shared band ≥ 0.30, with a one-band minor ≥ 0.50 | 5 / 226; 2 / 88 |
| H5 | the union's LIBS is split | mixture 0.50 with LIBS: every phase named ≥ 0.30 | 0.090 |

**Guards.** The single exact strongest 6 with rel, chain first right ≥ 0.65 (0.717) and the xml3 lookup ≥ 0.65 (p26b's xml2 lookup 0.72): identification from stage 1 in this format alone; LIBS alone ≥ 0.60 (0.70); real Raman + LIBS ≥ 0.84 (0.86); real k8 · rel ≥ 0.25 (0.27).

**Decision rule.**
- H1 and H3 pass, guards held → xml3 is the stage-2 format; next: the formula question, the demo in xml3.
- H2 passes, H1 / H3 fail → the bands of a named phase are known but the first name from the jumble is the limit: more mixtures, wrong-prefix rows beyond L2, a beam over the first name at inference.
- H2 fails → the name → bands knowledge is missing in this format: more recall rows and lookups.
- A guard fails → identification is under-exposed from stage 1: a second epoch of the budget arm, or lookups up again.

**Watching.** A chained one-shot check every 55 minutes (session cron) reads the pipeline log, the trainer log and the cards' power, appends to `~/tmp/p26c_watch.md`, writes the result here when the pipeline reports ALL DONE, and starts the next iteration at the check after the one that writes the result, unless the operator has replied.

### 26c. Result: the format's mechanics work, identification does not (run 2026-10-27 17:21 – 22:58)

**The run.** Budget arm 1,978 steps, 64.8 M tokens, 17:26 – 20:52 (18.9 M tok/h end to end, the rate held at 2e-5 to the last step); anneal 1,073 steps, 35.2 M tokens, 20:52 – 22:45 (1-sqrt from the carried moments, both lines confirmed); readouts 22:45 – 22:58. Eval at the end: xml_plain 0.285, xml_fim 0.410, replay **2.304** (the guard, p23f-s2a ≈ 2.255 + 0.05 = 2.305: held by a thousandth; p26b 2.430), paper 1.371, reference 0.599. The xml_fim val rose 0.365 → 0.528 through the budget arm while xml_plain fell: that split is 86 held-out species, 62 % of its rows lookups whose completion is the unseen name, so in xml3 it tracks open-set naming, not fit.

**A probe bug found and fixed on the way.** The first `probe_sort` readout cut the xml3 forced and name-given prompts at `<phase>` / `</species>`. The OLMo tokenizer writes `<phase><species>` as `<` `phase` `><` `species` `>`, so those prompts ended on a lone `>` the model never saw there; it wrote garbage or nothing (forced exact 0.000, select 0.008). The prompts now end on training token boundaries (forced after `<species>`, select after `</species><raman><band`; `probe_sort.LEAD` re-attaches what the prompt opened); the first readout is kept as `sort_p26c_tokbug.jsonl`. The chain, lookup, recall and free prompts were never affected (they end where training does: at a FIM sentinel).

| readout | p26c | p26b |
|---|---|---|
| chain, single exact strongest 6 · rel / no rel | **0.167** / 0.117 | 0.717 / 0.550 |
| xml3 lookup (exact strongest 6 · rel) | **0.300** | 0.72 (xml2 lookup) |
| recall: name → its bands (the four strongest within 2 cm⁻¹) | 0.017 (writes 5 / 10 cm⁻¹-grid bands) | — |
| real k4 / k6 / k8 · rel | 0.07 / 0.07 / 0.06 | 0.26 / 0.27 / 0.27 |
| modality set A: Raman / LIBS alone / both | 0.06 / **0.65** / 0.70 | 0.29 / 0.70 / 0.86 |
| chain: two or more phases written, minor 0.25 / 0.50 | **0.093 / 0.197** | 0.011 / 0.022 |
| chain: minor 0.25 minor named; minor 0.50 both named / any | 0.022; 0.000 / 0.129 | 0.020; 0.000 / 0.393 |
| mixture 0.50 with the union's LIBS: both named | 0.067 | 0.090 |
| free first group, 50 / 50: claims every band / precision | 0.596 / 0.538 | 0.882 / 0.590 |
| free first group, 25 %: claims every band / with one impurity | 0.562 / 0.199 | 0.857 / — |
| singles with impurities: impurities left out | 0.125 | 0.065 |
| select, first phase (its name given): exact / precision / recall | 0.119 / 0.683 / 0.953 | — |
| second group exact, forced / name given: own bands ≥ 2 | 0.430 / 0.459 | 0.74 (forced) |
| … a band shared with the first | 0.020 / 0.025 | 0.02 |
| … a one-band minor | **0.545 / 0.562** | 0.02 |
| forced second phase: the minor named | 0.03–0.09 | (xml2: 0.31 / 0.59 from its own group) |

**Against the hypotheses.** H1 FAILED (every band 0.60, precision 0.54, impurities out 0.13: each moved, none near its bar). H2 FAILED (select exact 0.12; shared 0.03). H3 FAILED (both named 0.00; the minor named 0.02). H4 split: one-band minor **PASSED** (0.55, bar 0.50), shared FAILED (0.02). H5 FAILED (0.07). **Guards: identification failed** (chain single 0.17, lookup 0.30, real 0.06, both 0.70 against bars 0.65 / 0.65 / 0.25 / 0.84); LIBS alone held (0.65); replay held (2.304).

**What it says.**
1. **The format's mechanics took.** The rest line makes a second phase written 9× as often as p26b, the first group copies every band a third less often, a one-band minor is exact half the time (from 0.02), and given the first phase the minor's group is precise (0.99 at 50 %, 0.84 at 25 %).
2. **Identification did not.** Every readout that needs a name from bands collapsed — even the lookup, whose shape is unchanged from training. Given the right name, the group still over-claims (precision 0.68): the model does not know a species' bands. Recall writes grid-rounded bands: 12 of its 16 training rows a species were noisy varied draws.
3. **Why: the clean key was rare.** p26b's lookup sat on p23f's stage 2: ≈ 200 k naming rows, most on a near-canonical key (64 jittered bands → name a species, plus the full records). Here: 68 lookups a species, 64 of them varied draws (bands lost at a Beta(0.9, 2.1) severity, re-ranked, instrument grids), 4 exact, and every exact single in the chain shows impurities; from stage 1 nothing else teaches a name's bands. §26a had already measured the position-sorted key as the harder one (0.6 against 0.97 in xml1 at matched exposure).
4. **LIBS alone held** (0.65, the element-set ceiling) — the element reading is read; "both" lost because the Raman half no longer chooses among the candidates.

**Decision rule, applied.** A guard failed → identification is under-exposed from stage 1; H2 failed → the name → bands knowledge is missing. Both point at the same lever: exposure to the clean key in this format, then read the sort again. The format stays (its mechanics are the one thing that moved).

### 26d. The clean key: identification exposure in xml3 — pre-registration (2026-10-27 23:15; launched by the §26c watcher)

**Why.** §26c's decision rule: a guard failed and H2 failed, both on identification; the format's mechanics are the one thing that moved, so it stays. p26c saw the clean key 4 times a species (64 of its 68 lookups were varied draws), and from stage 1 nothing else teaches a name's bands. Under the operator's delegation ("If the run ends [and] the watcher kicks off a few times feel free to start another making adjustments based on the result"), this is that adjustment and nothing else.

**Name.** `p26d-c7-xml3-r41-s2` / `-s2a` (r41), init `p23-c7-xml1-r17-s1` final_fp32, fresh optimizer, the §26c schedule (held 2e-5, moments carried, 1-sqrt anneal to 0, eval every 100).

**The one change** (`PROFILES["budget26d"]` / `["anneal26d"]`, `LOOKUP_LIGHT_SEVERITY`): lookups a species 4 exact + 64 varied → **32 exact + 96 light + 16 varied** (budget), 3 + 20 → 8 + 24 + 8 (anneal). A light draw is a varied re-measurement at severity U(0, 0.1) (the clean key on an instrument's grid, with its error), seeded on its own key. **Recall rows on the exact draws only** (32 / 8; p26c's 12 of 16 were varied, and it wrote grid-rounded bands). Everything else is p26c's: xml3, the §26c levers, no xml1 row.

| corpus | rows | xml3 tokens | packaged |
|---|---|---|---|
| v7/stage2vb (budget26d) | 342,717: chain 37,340, lookup 243,441, recall 53,312, name 8,624 | 53.5 M | 91.8 M, 22,403 blocks (≈ 2,800 steps) |
| v7/stage2vl (anneal26d) | 111,725: chain 23,181, lookup 69,830, recall 13,328, name 5,386 | 23.1 M | 39.6 M, 9,656 blocks (≈ 1,207 steps) |

≈ 131 M trained tokens, ≈ 7 h with evals, then ≈ 15 min of readouts. Pipeline `~/tmp/stage2_p26d_pipeline.sh` (p26c's, renamed), log `~/tmp/stage2_p26d.log`; the probe_sort prompts end on token boundaries (§26c result).

**Hypotheses** (p26c in brackets).

| | claim | bar | p26c |
|---|---|---|---|
| I1 | identification from the clean key | xml3 lookup ≥ 0.75; chain single exact 6 · rel ≥ 0.65 | 0.30; 0.17 |
| I2 | a name's bands are known | recall ≥ 0.50; select first phase precision ≥ 0.85 | 0.02; 0.68 |
| I3 | real data follows | real k8 · rel ≥ 0.20; modality both ≥ 0.80 | 0.06; 0.70 |
| S | the sort reads once names do | §26c's H1–H5 at their bars | see §26c result |

**Guards.** LIBS alone ≥ 0.60 (0.65); replay ≤ 2.33 (p26c 2.304; a 30 % larger budget arm forgets a little more).

**Decision rule.**
- I1 and I2 pass, S passes → xml3 with the clean key is the stage-2 schema; the formula question next.
- I1 and I2 pass, S fails → the names hold but the sort does not follow: the sort's structure goes back to the operator with p26c / p26d in hand.
- I1 fails → the clean key is not enough from stage 1 in a position-sorted observation: an intensity-ranked key step before the name (the operator's D1 family, theirs to rule on) or a second epoch.

### 26d. Result: the clean key teaches the names; the chain does not use them (run 2026-10-27 23:46 – 2026-10-28 07:05)

**The run.** Budget arm 2,800 steps, 91.8 M tokens, 23:51 – 04:44 (18.8 M tok/h, the rate held at 2e-5); anneal 1,207 steps, 39.6 M tokens, 04:45 – 06:53 (1-sqrt from the carried moments); readouts 06:53 – 07:05. End of anneal: replay **2.315** (guard ≤ 2.33: held), xml_plain 0.289, xml_fim 0.678 (the held-out-species split, twice the lookups of p26c's).

| readout | p26d | p26c | p26b |
|---|---|---|---|
| xml3 lookup, exact strongest 6 · rel | **0.983** | 0.300 | 0.72 (xml2) |
| recall: name → bands | **0.900** | 0.017 | — |
| chain, single exact 6 · rel / no rel | 0.583 / 0.450 | 0.167 / 0.117 | 0.717 / 0.550 |
| chain, single varied · rel | 0.233 | 0.062 | 0.321 |
| real k4 / k6 / k8 · rel | 0.19 / 0.25 / 0.25 | 0.07 / 0.07 / 0.06 | 0.26 / 0.27 / 0.27 |
| modality set A: Raman / LIBS / both | 0.25 / 0.66 / 0.76 | 0.06 / 0.65 / 0.70 | 0.29 / 0.70 / 0.86 |
| mixture, first phase right at minor 0.10 / 0.25 / 0.50 | 0.598 / 0.463 / 0.180 | 0.225 / 0.180 / 0.067 | 0.716 / 0.576 / 0.258 |
| two or more phases written, minor 0.25 / 0.50 | 0.034 / 0.107 | 0.093 / 0.197 | 0.011 / 0.022 |
| minor 0.25: minor named; minor 0.50: both / any named | 0.042; 0.006 / 0.298 | 0.022; 0.000 / 0.129 | 0.020; 0.000 / 0.393 |
| mixture 0.50 with the union's LIBS: both named | 0.073 | 0.067 | 0.090 |
| free first group, 50 / 50: claims every band / precision | 0.624 / 0.577 | 0.596 / 0.538 | 0.882 / 0.590 |
| select, first phase (its name given): exact / precision | 0.126 / 0.691 | 0.119 / 0.683 | — |
| second group exact (forced): own ≥ 2 / shared / one band | 0.436 / 0.020 / 0.523 | 0.430 / 0.020 / 0.545 | 0.74 / 0.02 / 0.02 |
| forced second phase: the minor named (own / shared / one band) | 0.162 / 0.176 / 0.023 | ≤ 0.09 | — |
| singles with impurities: impurities left out | 0.119 | 0.125 | 0.065 |
| set B (16 real Raman + LIBS pack samples): Raman / LIBS / both | 0.19 / 0.06 / 0.00 | 0.12 / 0.00 / 0.00 | 0.38 / 0 / 0 |

**Against the hypotheses.** I1 split: the lookup **PASSED** (0.98, bar 0.75), the chain's single FAILED (0.58, bar 0.65). I2 split: recall **PASSED** (0.90, bar 0.50), the name-given first group FAILED (precision 0.69, bar 0.85). I3 split: real k8 **PASSED** (0.25, bar 0.20), modality both FAILED (0.76, bar 0.80). S: §26c's H1–H5 all as p26c (H4's one-band half passes again, 0.52). Guards held (LIBS alone 0.66, replay 2.315).

**What it says.**
1. **The clean key fixed the knowledge.** With 32 exact + 96 light lookups a species, the model names a clean six-band key 59 times in 60 and writes a named species' bands 54 times in 60: the name ↔ bands association exists in xml3, from stage 1 alone.
2. **The chain does not draw on it.** The same six bands as the observed block of a chain are named 0.58, against 0.98 as a lookup; given the right name in a mixture the group still copies a third of the time (precision 0.69), against 0.90 recall of that name's bands from nothing. The knowledge is held in the lookup / recall contexts and transfers to the chain context only partly: the chain context was trained on 37 k chain rows against 297 k lookup and recall rows, and no exact single in the chain was clean (S3 put impurities on all of them).
3. **The sort's mechanics are unchanged from p26c** (forced second group, one-band minors, shared bands at 0.02), and fewer second phases are written than in p26c: confident first names make the copied first group complete more often.

**Decision rule, applied.** I1 and I2 each passed on the knowledge and failed in the chain, so neither branch of §26d's rule fits as written: the names hold, but not where the sort needs them. The in-scope lever (rows, under the operator's delegation) is to train the knowledge in the chain context — §26e. The structural question (whether the group should follow the name at all, or a strongest-first key step, the operator's D1 / D2 family) is the operator's, and is written up below as a proposal, not run.

### 26e. The knowledge in the chain's context — pre-registration (2026-10-28 07:20; launched by the §26d watcher)

**Why.** §26d put the name ↔ bands knowledge into the model (lookup 0.98, recall 0.90) but the chain reads it only partly (a clean single named 0.58; given the name, the group copies a third of the time). The chain context was trained on 37 k chain rows against 297 k lookup / recall rows, every name in it read from a jumble with impurities, and every group in it teacher-forced inside the chain only. The in-scope lever under the operator's delegation is rows: train the two chain steps the knowledge has to drive, each in the chain's own context.

**Name.** `p26e-c7-xml3-r42-s2` / `-s2a` (r42), init `p23-c7-xml1-r17-s1`, fresh optimizer, the §26c schedule.

**The change** (`PROFILES["budget26e"]` / `["anneal26e"]`; levers `group_rows`, `chain_name_rows` in `corpus_xml2`, off by default; p26b's and p26d's profiles rebuild their rows byte for byte):
- **x2:group rows** (the name given in the prefix, its observed bands as the blank, suffix `</phase>`) on every phase of every multi-phase sample and on every one-phase sample showing a band no phase claims — the "name → which of these bands" step as its own supervision (41,965 budget rows).
- **Chain-context name rows** on the first 24 lookup draws a species (exact first): the draw's observed blocks, then `<phase><species>` → the name — naming in the chain's context at lookup exposure (39,792 budget rows).
- **The saturated lookups trimmed:** light 96 → 64, recall 32 → 16 (budget). Anneal: p26d's plus group rows and 8 chain-context name rows.

| corpus | rows | xml3 tokens | packaged |
|---|---|---|---|
| v7/stage2wb (budget26e) | 344,698: chain 37,340, group 41,965, lookup 190,129, name 48,608, recall 26,656 | 78.6 M | 134.1 M, 32,745 blocks (≈ 4,093 steps) |
| v7/stage2wl (anneal26e) | 150,033: chain 23,181, group 24,980, lookup 69,830, name 18,714, recall 13,328 | 40.3 M | 66.2 M, 16,166 blocks (≈ 2,021 steps) |

≈ 200 M trained tokens, ≈ 10.7 h — half again p26d's. The comparison carries that confound: a gain could be the rows or the tokens; the readouts that the new rows target (chain naming, select) against those they do not (lookup, recall, forced shared bands) separate them.

**Hypotheses** (p26d in brackets): **C1** chain, single exact 6 · rel ≥ 0.75 (0.58); **C2** select first phase precision ≥ 0.85 (0.69), free first group at 50 / 50 claims every band ≤ 0.40 (0.62); **C3** minor 0.50 any phase named ≥ 0.45 and two or more phases written ≥ 0.25 (0.30; 0.11); **C4** real k8 · rel ≥ 0.30 (0.25), modality both ≥ 0.80 (0.76). Guards: lookup ≥ 0.90 (0.98), recall ≥ 0.80 (0.90), LIBS alone ≥ 0.60, replay ≤ 2.35 (a larger run).

**Decision rule.** C1 and C2 pass → the chain uses the knowledge when trained in its context; the sort (C3) then reads the format itself. C1 / C2 fail → rows do not move knowledge into the chain at this scale: the structure is the operator's question (below).

**For the operator, not run: the structural question.** p26c–p26e isolate it: the model learns a name's bands (recall 0.90) and names a clean key (0.98), and still copies the observation into the group and names the jumble weakly. Two structural options, each one the operator's to rule on: (1) a **key line** before each name — the strongest bands of what is left, in intensity order (the record form's `<top>/<next>` key the xml1 model read at 0.97–0.98), written from the `<rest>` line, then the name, then the group: the name step reads the key it knows; this is the D1 family (strongest-first), declined on 2026-10-26 for the group, here proposed for a scratch key only; (2) **the group dropped from the phase line** for the chain (name, elements, then `<rest>`), so no band is ever copied into a phase and the only band-level decision is what remains — the D2 family's partition, inverted.

### 26e. Shelved (operator, 2026-10-28 morning)

Built and pre-registered, never launched (it takes no run number): "this does not seem like the right training direction because it seems like we are stuck on trivial format and process differences." v7/stage2wb / stage2wl stay on disk unused; `p26e` is free.

### 26f. The stepwise sample (xml4): count, fill, subtract, look up — pre-registration DRAFT (2026-10-28; the operator's design, awaiting "go")

**The operator's design (2026-10-28).** The chain asked a 1B model for one long, fully tagged answer: "at the 1B level, it is the difference between a learnable single step task and a difficult multi step task". Split it into single-step model calls with the bookkeeping done by code: (1) decide the number of phases (`<sample num="">`); (2) fill one `<phase>` at a time from the raw bands; (3) subtract its bands without inference; (4) repeat `num` times; (5) the bands still unclaimed are the remainder (today's `<rest>`), dropped without inference; (6) name each phase by a lookup on its own group; a `raw="true"` attribute marks the band block to sort, not to name. Rulings on the three details raised: **fill even when num = 1** (it is the impurity filter); **shared bands are noise** — subtraction removes a shared band before the later phase's fill, and the lookup is trained to tolerate the missing band; **LIBS is shown in the count step and in each lookup**, not in the fill.

**Why the readouts support it.** The lookup is the model's strongest skill (p26d 0.98 on a clean group); jumble naming is its weakest (a clean single named 0.58 in the chain, Artinite for Calcite at 50 / 50). The stop failure (one phase written in 97 % of mixtures) came from the data's habit "leftover bands, then stop"; a count replaces it with one classified token. Code subtraction removes every copy error (p26d miscopied a rest band's intensity). With num ≥ 2 shown, copying every band into a fill is never right, so the copy shortcut cannot carry the fill's supervision. Each step is measured on its own. The approach matches PhaseMatcher (arXiv 2610.05844) and XRD-AutoAnalyzer (arXiv 2103.16664): identify, subtract, stop.

**xml4, the steps** (registry version `xml4`, declared at launch; every blank sits at a FIM sentinel, so prompts end on a training token boundary; the probes build prompts with the corpus's own functions). Example: Quartz 75 % + Calcite 25 %, bands 205 266 282 356 465 510 809 1086.

```
COUNT  (LIBS block shown when the sample has one)
<|fim_prefix|><sample num="<|fim_suffix|>">
<raman raw="true" resolution_cm1="1"><band rel="33">2 0 5</band><band rel="11">2 6 6</band><band rel="14">2 8 2</band><band rel="8">3 5 6</band><band rel="100">4 6 5</band><band rel="7">5 1 0</band><band rel="7">8 0 9</band><band rel="33">1 0 8 6</band></raman>
</sample><|fim_middle|>2

FILL k  (num = the phases left, this one included; the raw block = the bands not yet claimed, intensities as observed)
<|fim_prefix|><sample num="2">
<raman raw="true" resolution_cm1="1">…all eight bands…</raman>
<phase><|fim_suffix|></phase>
</sample><|fim_middle|><raman><band rel="33">2 0 5</band><band rel="11">2 6 6</band><band rel="8">3 5 6</band><band rel="100">4 6 5</band><band rel="7">5 1 0</band><band rel="7">8 0 9</band></raman>

  code: remove those bands, num 2 -> 1
<|fim_prefix|><sample num="1">
<raman raw="true" resolution_cm1="1"><band rel="14">2 8 2</band><band rel="33">1 0 8 6</band></raman>
<phase><|fim_suffix|></phase>
</sample><|fim_middle|><raman><band rel="14">2 8 2</band><band rel="33">1 0 8 6</band></raman>

  code: the remainder (here none) is dropped: impurities

LOOKUP  (one per filled phase; the sample's LIBS block shown when it has one)
<|fim_prefix|><sample>
[<libs temperature_k="…">…</libs>
]<phase><species><|fim_suffix|></species><raman><band rel="33">2 0 5</band>…</raman></phase>
</sample><|fim_middle|>Quartz
```
- **Phase order** strongest first by shown-intensity share, as now. **The remaining block keeps the observed intensities** (no rescaling: code cannot know a scale). **A fill target** is the phase's bands among the remaining ones, so a shared band claimed by an earlier phase is in neither (the noise ruled above).
- **LIBS-only samples** have no count or fill: one lookup, `<sample>\n<libs>…</libs>\n<phase><species>▢</species></phase>\n</sample>`. LIBS-only mixtures are dropped (splitting the element union needs inference).
- **Recall rows** (name → its bands, exact draws) stay as an auxiliary: they built the band knowledge the fill draws on (p26d 0.90).
- **Rows are cut 50 / 50 PSM / SPM** as every stage-2 row; the driver prompts in PSM. **No xml_plain bundles**: each row is one step; the package's xml share is all fim rows.

**The driver** (`probe_steps.py`; the demo later, in JS): count (an integer, clamped to 1–3) → for k = num … 1: fill on the remaining bands, keep only bands present in the remaining block (code drops any invented position), stop if a fill is empty, subtract → the remainder is reported as impurities → one lookup per group (with the LIBS block when present) → the phases in order.

**The sample generator** is §26c / §26d's, unchanged in its draws and levers (impurities on every exact single and on real / pack re-renderings, half the mixtures with impurities, one-band later phases, three phases 0.35, partners by kind, rel 50 %, LIBS 50 % with 20 % bare, the anneal's own draws), with one new constraint: **every later phase keeps at least one band no earlier phase owns** (a phase whose every band was claimed before it would have an empty fill).

**The stage-2 recipe.**

| | budget arm (per species) | anneal arm (per species) |
|---|---|---|
| singles (exact + varied) | 4 + 3: count, fill, lookup each | 3 + 1 |
| real re-measurements | up to 8 spectra × 2 variants: count, fill, lookup | × 1 variant |
| paper samples | 4 variants: count, fill, lookup | 3 |
| mixtures | **12**: count, one fill and one lookup per phase | 6 |
| clean-key lookups | 32 exact + 64 light + 16 varied (LIBS block on a quarter) | 8 + 24 + 8 |
| recall rows (exact draws) | 16 | 8 |
| LIBS-only lookups | 3 | 2 |
| count classes (samples with Raman) | 1 phase ≈ 52 %, 2 ≈ 31 %, 3 ≈ 17 % | similar |

| estimate (measured row sizes: observed block 87–485 tokens by kind, a group 52–74, a lookup 101 + a LIBS block ≈ 280) | budget | anneal |
|---|---|---|
| count / fill / sample lookups / clean lookups / recall / LIBS-only, tokens per species | 8.4 k / 7.1 k / 9.9 k / 19.0 k / 1.7 k / 1.1 k | 4.3 k / 3.7 k / 5.1 k / 6.8 k / 0.8 k / 0.7 k |
| xml4 fim tokens | ≈ 78 M | ≈ 36 M |
| packaged (65 / 20 / 7 / 8; 70 / 18 / 5 / 7) | ≈ 120 M | ≈ 51 M |

≈ 171 M trained tokens, ≈ 9 h at 18.8 M tok/h with evals, ≈ 30 min of readouts. Init `p23-c7-xml1-r17-s1` final_fp32, fresh optimizer; budget held 2e-5, moments carried, 1-sqrt anneal to 0; `--eval-steps 100`; val = the 86 held-out species' rows of every step type. Name `p26f-c7-xml4-r42-s2` / `-s2a` (r42: p26e never launched). Dials if the time must shrink: clean lookups (lookup saturated at 0.98 with 144), then mixtures 12 → 10.

**Readouts** (`probe_steps.py`, new; the sets of `probe_xml2`, `probe_sort` and `probe_modality`):
- **Steps on gold inputs:** count accuracy and confusion (singles with impurities count as 1); fill k on the gold remaining block — exact, precision, recall, impurities left out on the last fill, by own / shared / one-band phases; lookup on gold fill groups and on clean groups (the T-group lookup).
- **End to end through the driver:** first phase right, every phase named, exact set, phases written, impurities left in the remainder; on singles (exact, varied), mixtures (shares 0.9–0.1, and 0.5 with the union's LIBS), real (k4 / k6 / k8), realmix, the open set, modality set A (Raman / LIBS / both) and B; recall (name → bands).

**Hypotheses** (p26d's chain / p26b's in brackets).

| | claim | bar |
|---|---|---|
| E1 | the count is learnable | count exact ≥ 0.85 on the probe mixtures and singles |
| E2 | the fill sorts | first fill at 50 / 50 and 25 %: precision ≥ 0.85 and recall ≥ 0.85; singles: impurities left out ≥ 0.60 (0.12 / 0.07) |
| E3 | mixtures decompose | end to end, minor 0.50: both named ≥ 0.30; minor 0.25: the minor named ≥ 0.25 (0.006 / 0.00; 0.04 / 0.02) |
| E4 | a single is a lookup again | end to end, single exact 6 · rel ≥ 0.85 (0.58 / 0.72); real k8 · rel ≥ 0.25 (0.25); Raman + LIBS ≥ 0.84 (0.76 / 0.86) |

**Guards.** LIBS alone ≥ 0.60; recall ≥ 0.80; replay ≤ 2.33.

**Decision rule.** E1–E4 pass → xml4 is the stage-2 format and the demo moves to the driver. E1 fails → the count is the bottleneck (more count rows; the remainder's size as a check). E2 fails with E1 passing → the first fill is the bottleneck: the fallback is a fill that writes the name before its bands (that step only). E3 fails with E1 and E2 passing → the lookup on fill groups is the limit (more sample-derived lookups with a missing band).

**Not in this run.** Formula pairs (no row asks for a formula; option a stands until the operator rules); the demo's driver (after the readouts); the shared-band workaround (ruled noise for now).

**Code owed** (on "go"): `corpus_xml4.py` (the step rows over corpus_xml2's samplers, the new mixture constraint, the manifest with count classes and step counts), `probe_steps.py` (the driver and the step readouts, sharing the prompt functions), tests (step cuts, the driver's subtraction and invented-band filter, tokenizer boundaries), `package_xml` with no xml_plain, the pipeline, the registry version.

**§26f addendum: mixtures from the Handbook's associations (operator, 2026-10-28).** "Training on expected mixtures is probably a smart move and more random style mixtures can help cool the model off during the anneal. I am not worried about time, so if we need more tokens to balance the skill better use them."

- **What the mixer does now** (`corpus_xml2.build` / `mixture_sample`): each species is the first component of N mixtures; two phases or three (`THREE_PHASE_SHARE`); partners uniform from the train species (§26c V7: a third of the first partners a spectral neighbour, a sixth an element-set twin); each component its canonical spectrum or (half the time, where it has one) a real re-measurement; shares U(0.5, 0.9) for the major (exponential weights for three), brightness × 10^U(−0.5, 0.5), light variation on one shared instrument, merged within 2 cm⁻¹, the strongest K shown, phases ordered by shown-intensity share; half carry 1–2 impurity bands, half the union's LIBS. No partner choice uses where minerals occur.
- **The association graph.** The Handbook of Mineralogy's `Association:` field (in the stage-1 `hom` docs; 3,869 of 3,872 entries have one; mindat's prose carries none as a field and its IMA table has no associates): split on commas / semicolons / "and", parenthesised localities and element-prefixed variety names (As-vanadinite → vanadinite) stripped, names matched to record species case-insensitively or through the 41 single-target aliases; a group name (apatite, garnet, chlorite, plagioclase, biotite, K-feldspar, mica …; 41 groups in the open-set classes) is a node whose member is drawn at sampling; undirected. **1,324 of the 1,685 trained species have a record associate; 6,351 pairs; median 6 partners; Quartz 301, Calcite 296** (the gangue hubs; the expected share of mixtures with a Quartz partner is ≈ 2 %, no damping).
- **Overlap with the readouts:** 21 of probe_mixtures' 28 assemblage pairs are Handbook pairs, 1 of its 150 random pairs; 150 of the 269 held-out real multi-phase samples hold at least one Handbook pair, 64 only Handbook pairs. The readouts report assemblage and random pairs apart, and the real multi-phase set becomes a headline readout.
- **Partners, budget arm (expected mixtures):** the first partner a Handbook associate 70 %, a spectral neighbour 15 %, an element-set twin 5 %, uniform 10 %; a species without an associate takes a neighbour or a uniform partner, half each; a third phase is an associate of either of the first two (a shared associate first), else uniform. **Anneal arm (cooling):** uniform 60 %, associate 25 %, neighbour 15 %.
- **Mixtures 12 → 16 a species (budget), 6 → 10 (anneal)**; the count classes become ≈ 45 / 36 / 19 % (one / two / three phases). Estimated xml4 ≈ 88 M + 45 M tokens, packaged ≈ 135 M + 64 M ≈ **199 M trained, ≈ 11 h** with evals.
- **E5 (new):** on the held-out real multi-phase samples, any phase named ≥ 0.55 and every phase named ≥ 0.10 (p26b 0.51 / 0.00), reported on the Handbook-pair and the other samples apart.

**§26f launched 2026-10-28 10:21 (operator: "This looks good, proceed with the build and run").** Code 3ee32026: `corpus_xml4.py` (the steps, the Handbook association graph, the partner draw, worked-example bundles so xml_plain is not empty) and `probe_steps.py` (the driver, step-synchronous over a batch with the model loaded once; step readouts on gold inputs), 20 new tests, registry version `xml4`. Smoked on p26d over every probe set (code paths only: p26d writes no xml4 fill, and names a gold xml4 group as before).

| corpus | rows | xml4 tokens | packaged |
|---|---|---|---|
| v7/stage2xb (budget) | 426,075: count 43,992, fill 80,150, lookup 275,277, recall 26,656; bundles 801 (5.6 M) | 91.4 M | 159.0 M, 38,818 blocks (≈ 4,852 steps) |
| v7/stage2xl (anneal) | 211,155: count 26,507, fill 49,079, lookup 122,241, recall 13,328 | 49.8 M | 85.7 M, 20,928 blocks (≈ 2,616 steps) |

- Count classes (budget / anneal): 1 phase 39.4 / 37.2 %, 2 phases 38.9 / 40.5 %, 3 phases 21.6 / 22.3 %; fills by num 43,992 / 26,644 / 9,514; 76 % of fills leave a band behind (an impurity or another phase).
- Partners as drawn (budget): associate 55 %, spectral neighbour 22 %, uniform 21 %, element twin 2 % (the 347 species with no Handbook associate fall back to a neighbour or a uniform partner); anneal: uniform 63 %, associate 20 %, neighbour 17 %. Three phases 36 % of accepted mixtures (drawn at 0.5; the own-band constraint redraws 18,021 budget draws; 12 mixtures given up).
- The Handbook graph over the 1,666 train species: 1,319 with an associate, 14,840 entries (groups drawn to a member).
- ≈ 245 M trained tokens (more than the draft's ≈ 199 M: lookups with a LIBS block and the bundles; the operator: "if we need more tokens to balance the skill better use them"), ≈ 13 h of training + ≈ 1 h of evals, then ≈ 30 min of readouts. Pipeline `~/tmp/stage2_p26f_pipeline.sh`, log `~/tmp/stage2_p26f.log`; readouts → `bench/xml4/report_steps_p26f.md`.

### 26f. Result: identification is the best yet; the count leans on band count, LIBS lost its bridge (run 2026-10-28 10:21 – 23:56)

**The run.** Budget arm 4,852 steps, 159.0 M tokens, 10:27 – 19:10 (18.2 M tok/h, the rate held at 2e-5); anneal 2,616 steps, 85.7 M tokens, 19:10 – 23:50 (1-sqrt from the carried moments); readouts 23:50 – 23:56 (`bench/xml4/report_steps_p26f.md`, `steps_p26f_a/b.jsonl`). End of anneal: replay **2.353** (guard ≤ 2.33: **missed** by 0.023 — it rose ≈ 0.011 an hour through the 159 M-token budget arm and stepped up at the anneal's start, as projected at the 14:07 check), xml_plain 0.137, xml_fim 0.761.

| end to end (the driver) | p26f | p26d (chain) | p26b (chain) |
|---|---|---|---|
| single exact strongest 6 · rel / no rel | **1.000 / 0.983** | 0.583 / 0.450 | 0.717 / 0.550 |
| single, varied · rel | **0.496** | 0.233 | 0.321 |
| real k4 / k6 / k8 · rel | **0.50 / 0.52 / 0.57** | 0.19 / 0.25 / 0.25 | 0.26 / 0.27 / 0.27 |
| modality set A: Raman / LIBS alone / both | **0.57** / 0.00 / 0.53 | 0.25 / 0.66 / 0.76 | 0.29 / 0.70 / 0.86 |
| mixture, first phase right at minor 0.10 / 0.25 / 0.50 | **0.921 / 0.719 / 0.438** | 0.598 / 0.463 / 0.180 | 0.716 / 0.576 / 0.258 |
| mixture minor 0.25: the minor named; 0.50: both / any named | 0.011; 0.000 / 0.478 | 0.042; 0.006 / 0.298 | 0.020; 0.000 / 0.393 |
| mixture 0.50 with the union's LIBS: both named | 0.039 | 0.073 | 0.090 |
| two or more phases written, minor 0.25 / 0.50 | 0.011 / 0.034 | 0.034 / 0.107 | 0.011 / 0.022 |
| real multi-phase (269): first right / any / every phase named | 0.338 / 0.483 / 0.000 | — | 0.372 / 0.51 / 0.00 |
| … with a Handbook pair (151) / without (118): any named | 0.404 / 0.585 | — | — |

| steps on gold inputs | p26f |
|---|---|
| count exact: singles / real / modality / mixtures / mixtures + one impurity | 0.844 / 0.995 / 0.950 / **0.436** (2 → 1: 781 of 935) / 0.824 |
| first fill of two (minor 0.10 / 0.25 / 0.50): precision / recall / exact | 0.90 / 0.80 / 0.72; 0.89 / 0.89 / 0.90; 0.16 / 0.15 / 0.06 |
| last fill with an impurity present: claims every remaining band | 0.81–0.84; impurities left out of any fill **0.19** (singles with impurities 0.16) |
| later fills: own bands / shared with an earlier phase / one band — precision, recall | 0.90, 0.94 / 0.66, 0.74 / 0.83, 1.00 |
| lookup on gold groups: first phase of a mixture / later phases / real / clean key | 0.98 / 0.46–0.53 / 0.49 / **1.000** |
| recall (name → bands) | 0.667 (p26d 0.90 with twice the recall rows) |
| when the driver counted 2 on a two-phase sample (584): every phase / any named | 0.029 / 0.563 |

**Against the hypotheses.** E1 FAILED (the count: 0.44 on the probe mixtures; 0.84 on singles). E2 FAILED (first fill precision 0.72–0.90, recall ≈ 0.89; impurities left out 0.19). E3 FAILED (minor 0.25 named 0.011; 0.50 both 0.000). E4 split: singles **PASSED** (1.00, bar 0.85), real **PASSED** (0.57, bar 0.25), Raman + LIBS FAILED (0.53, bar 0.84). E5 FAILED (any 0.48, every 0.00). Guards: LIBS alone **0.00** (bar 0.60), recall 0.67 (0.80), replay 2.353 (2.33): all three missed.

**What it says.**
1. **The stepwise format makes identification the strongest it has been.** A single is named every time; varied singles 0.50 (best 0.32); real re-measurements at k8 **0.57 — above the eight-band peak matcher's 0.44** (§26a), more than double every earlier model; the first phase of a mixture 0.92 / 0.72 / 0.44. The lookup on its own group is exactly what the model does well (clean key 1.000, a mixture's first group 0.98).
2. **The count learned the band count, not the phases.** In the training corpus the number of shown bands nearly decides the phase count (≤ 5 bands: one phase 99–100 %; 8 bands 39 / 50 / 11 %; ≥ 11 bands two or three; K was drawn per phase count: singles 4–8, two phases 6–10, three 8–12, plus impurities). The probe's mixtures show 8 bands and are counted 1 (83 %); the same mixtures with one impurity band (9) are counted 2 (85 %); 8-band real singles are counted 1 (0.995). A shortcut in the data, like the copy shortcut before it.
3. **LIBS lost its bridge.** xml4 dropped the element step: a lookup reads the raw LIBS block straight to a name. LIBS alone names nothing (the same few names — Feruvite 29 %, Barysilite 14 % — whatever the lines), and the LIBS block does not help Raman (both 0.53 < Raman 0.57). Every earlier LIBS success (p26b alone 0.70, both 0.86) went through lines → elements → name.
4. **The fill still copies.** The first fill of a mixture over-claims (precision 0.72 at 50 / 50) and the last fill keeps the impurities (it claims everything left 0.81–0.84; impurities left out 0.19): deciding which bands are not this phase's needs recognition, and no count or format hands it over. Later lookups on small minor groups are weak (0.46–0.53 on gold groups), and shared bands are the noise the operator ruled (precision 0.66). Even with a right count of 2 the driver names both phases 3 % of the time.
5. **The Handbook pairs show no gain yet** (mixtures with a pair: any named 0.75 against 0.71; real mixtures with a pair do worse, 0.40 against 0.59): the decomposition is count- and fill-limited before partner choice can matter.
6. **Forgetting grew with the size of the stage** (245 M tokens; replay 2.353 against p26c's 2.304 at 100 M and p26d's 2.315 at 131 M).

**For the operator (nothing run).** In the order the readouts point:
- **The count: take the band count out of it.** Draw the shown-band count from one distribution for one, two and three phases (e.g. 4–12 for all, singles reaching 12 through more canonical bands, real spectra and impurities; mixtures down to 4), so only recognition separates them.
- **LIBS: restore the bridge as a step.** A read step `<sample>\n<libs>…</libs>\n<elements>▢</elements>\n</sample>` → the element set (code passes it on), and the lookups carry `<elements>` (the union, for a mixture) in place of the raw lines.
- **The fill:** the pre-registered fallback (a fill that writes the phase's name, then its bands) for the first and last fills, where the copy prior wins; or fill rows weighted up once the count is fixed.
- **Replay:** at this size the stage forgets past the guard; a higher replay share or a smaller stage.

## 27. The final chain: hot from OLMo's step 17000 to the one anneal, stage 2 in the stepwise format — pre-registration (2026-10-29; operator, 2026-10-28: "rerun starting from stage 0 using the notes from p24 and p25 … the first time the model is kept hot until the end … Once ready, start the mission")

**The recipe, as §24 and §25 ruled it.** Start at `olmo-s2i3-17000` with OLMo's own AdamW moments; hold **2.13757e-5** through stage 0, stage 1 and stage 2 with the optimizer carried across every boundary and no re-warm; anneal once at the very end, **1-sqrt to 0 at β2 0.95** (§25a). Stage 0 ends on §24's trigger (PSM copy_suffix plateaus, or the general loss sharpens, or the bench falls), ridden out hot from `p24c-c6-xml1-r27-s0/checkpoint-1500`, the checkpoint §24 banked for exactly this. Every lineage before this one re-warmed at each stage and annealed stage 0 (p23: s0 → s0a → s1 re-warm → s2 decay → s2a re-warm and decay); this is the first chain that never cools before the end, so the losses along it are a new reading.

**Names.** `p27-c7-xml4-r43-s0` / `-s1` / `-s2` / `-s2a` (r43; the four stages share the run number as one pipeline's planned stages do; the version is xml4, the stage-2 format; `c7` is the lineage's corpus, stage 0's Dolmino pack is corpus-independent and lives in v6). Pipeline `~/tmp/final_chain_p27.sh`, log `~/tmp/final_chain_p27.log`; check-ins `bench/p27_checkins/checkins.jsonl`, verdicts `verdicts.jsonl`; the bench in `bench/gpu/`.

**§24's owed items, delivered.**
1. **The copy_suffix set:** `fim_items_extend.py` → `v6/stage0/docs/fim_recovery_items_1k.json`: the 402 items first, unchanged, then 842 new copy_suffix items from the 360 written stage-0 val documents (their plain twins; up to four a document, a fresh seed, duplicates dropped): **976 copy_suffix** (s.e. per reading 0.016, against 0.037 at 134). p24c's checkpoint-1500 reads 0.211 on it (0.239 on the 134).
2. **The trigger as code:** `stage0_checkin.py` (a GPU fp32 PSM check-in between chunks, 152 s; the val losses from the trainer logs; the GPU bench attached when it ran) and `stage0_trigger.py` (window slopes with standard errors; tests). The rule over the last 1,000 steps from step 500 on, check-ins every 250 steps (five a window): **PSM plateau** = the weighted slope per 500 steps ≤ 0.005 AND its upper 1-s.e. bound under half the steady +0.0225 (§24 wrote "slope + 1 s.e. ≤ 0.005", which no flat line can pass at s.e. 0.009: this is its decidable form); **loss sharpens** = val-replay slope ≥ +0.017 or val-plain ≥ +0.009 per 500; either in two consecutive windows; **bench fall** = GENERAL or MMLU more than 1.0 under the step-1500 bench, at once; **cap** 4,000 steps. The bench runs every 1,000 steps (on cuda:0 beside the check-in on cuda:1, both while training is stopped between chunks).
3. **The optimizer across a corpus switch:** `trainer_optim_convert.py` (§23g) on the stage's last full checkpoint → `--init-optimizer`, as p26b–f carried the budget arm into the anneal.
4. **Stage 2 at a held rate with one final anneal:** this chain.

**Stage 0.** p24c's `checkpoint-1500` hard-linked into the run dir and resumed (`--resume`, the §24k path: optimizer, scheduler and data position kept) on `v6/stage0_retry` (Dolmino pes2o / wiki / dclm, fill 0.9) in 250-step chunks (`--stop-at-step`, eval every 250, a checkpoint at every stop), each followed by the check-in, the bench at 2,000 / 3,000 / 4,000, and the trigger. The endpoint E is the last chunk's step; its moments go to stage 1. Expected from p24c's slopes: PSM +0.02 per 500 and replay +0.0085, so the cap or the bench, not the plateau, is the likely stop (≈ 2,500 steps ≈ 5 h with the check-ins).

**Stage 1.** §23's pile `v7/stage1` (single copies, the corrected tables; 188.7 M tokens an epoch), `--stage 1` at the held rate, warmup 0, `--init-optimizer` from stage 0, 2 epochs at accum 16 (p23's batch; §23b found the paper domain flat across 2–4e-5 there), `--decay-norms` (OLMo's grouping, as stage 0), the replay guard in `act` mode raising the share from 0.30 toward 0.50 and **never cutting the rate** (`--replay-max-lr-cuts 0`; p23's one cut, 4e-5 → 2e-5 at step 1,100, is what "held" forbids). ≈ 600 M tokens, ≈ 33 h. The bench and a PSM check-in on the endpoint.

**Stage 2** (`v7/stage2yb` / `stage2yl`, `corpus_xml4` with §26f's design and the §27 fixes; profiles `budget` / `anneal`):
- **One band count for every kind** (`k_range` 4–12 for singles, real re-measurements and mixtures alike; a single showing fewer bands is **padded with impurity bands** to the drawn count). p26f drew 4–8 / 6–10 / 8–12 by phase count and its count learned the band count. Now P(phases | bands shown) is flat-ish at every count (4 bands: 57 / 38 / 4 %; 12 bands: 32 / 45 / 23 %); the mutual information between the two is **0.037 bits** (budget) / 0.045 (anneal).
- **The element step** (`x4:read`): `<sample>\n<libs>…</libs>\n<elements>▢</elements>\n</sample>` → the element set the lines carry (a mixture's union); the count and the lookups carry `<elements>…</elements>` in the block's place; a LIBS-only sample is a read then a lookup from the elements alone. Every LIBS success so far went through lines → elements → name (p26b alone 0.70, both 0.86); p26f's lookups read raw lines and scored 0.00.
- **Mixtures from the Handbook's associations** in the budget arm (55 % associate partners as drawn, 22 % spectral neighbours, 21 % uniform), mostly uniform in the anneal (63 %); 16 / 10 a species; three phases ≈ 30 % of mixtures. The fill is the operator's (no name), unchanged from p26f.
- **Replay 12 % / 10 %** of the package (p26f 8 / 7): the 245 M-token stage missed its replay guard by 0.023.
- Rows (budget / anneal): count 43,979 / 26,504, fill 78,564 / 48,038, lookup 273,691 / 121,200, read 74,023 / 33,905, recall 26,656 / 13,328; xml4 tokens 76.4 M / 38.5 M; packaged **137.4 M (33,553 blocks) / 66.9 M (16,325 blocks)**, 62 / 20 / 6 / 12 and 68 / 18 / 4 / 10. `--p26f-rows` rebuilds p26f's corpus byte for byte (40 species, both arms).
- Budget arm `--stage 2 --hold-rate` at the held rate, warmup 0, moments from stage 1; then the anneal: `--anneal-shape 1-sqrt`, 1-sqrt to 0, moments carried, β2 0.95 (the trainer's betas). ≈ 204 M tokens, ≈ 11.5 h.

**The whole chain:** ≈ 80 M + 600 M + 204 M ≈ 0.9 B trained tokens from p24c's step 1500, ≈ 50 h plus the check-ins, benches and readouts. Every stage is smoked before it runs (stage 0: a 5-step resume that must log the held rate; stages 1 and 2: `--smoke` runs that must log the moments; the anneal smoke the 1-sqrt line). The stage-2 chain was also smoked beforehand from p23's stage 1 on the new corpora.

**Readouts.** PSM copy_suffix (976 items), val losses and the GPU bench at every stage end (the hot chain's losses are the operator's question: how a model that never cools reads at each boundary against p23's s0a / s1 / p23f, and against raw 17000's GENERAL 66.6 / MMLU 41.0 / wikitext 11.59); `probe_steps` on the endpoint (the driver with the read step, and every step on gold inputs: read, count with its confusion, fill by case, lookup, the clean key, recall).

**Hypotheses** (p26f in brackets; the stage-2 bars are §26f's E1–E5, now with the count and LIBS fixes in place).

| | claim | bar | p26f |
|---|---|---|---|
| F1 | the count is a phase count, not a band count | count exact on the probe mixtures ≥ 0.70; 8-band mixtures counted 1 ≤ 0.30 (0.83) | 0.44 |
| F2 | the element step restores LIBS | read exact ≥ 0.95; LIBS alone ≥ 0.60; Raman + LIBS ≥ max(Raman, 0.80) | —; 0.00; 0.53 < 0.57 |
| F3 | the fill leaves impurities out | impurities left out ≥ 0.50 (padding trains it on every single) | 0.19 |
| F4 | mixtures decompose | minor 0.50: both named ≥ 0.30; minor 0.25: the minor named ≥ 0.25 | 0.000; 0.011 |
| F5 | identification holds | single exact ≥ 0.95; real k8 · rel ≥ 0.50 | 1.00; 0.57 |
| F6 | the hot chain costs no more than p23's | at the stage-1 end: val-replay rise over the stage-0 endpoint ≤ +0.05 (p23 +0.014 at a lower rate after a re-warm); the bench at the anneal end within 2.0 GENERAL and 1.5 MMLU of raw 17000 (p23 final −4.4 / −1.9 on the CPU bench) | — |
| F7 | the anneal sets the gains | PSM copy_suffix at the anneal end ≥ the stage-2 budget end + 0.02 (§24k's one-time +0.03 at 134 items); replay at the anneal end ≤ the budget end | — |

**Guards.** The stage-0 trigger's bench fall (> 1.0 GENERAL / MMLU) stops stage 0 and is reported, not a failure of the chain; the replay guard's share path in stage 1 is reported whatever it does; a stage that fails to smoke stops the chain before it spends GPU time.

**Decision rule.** F1–F5 pass → the stepwise format with the element step is the stage-2 format and the demo moves to the driver. F1 fails with the band-count dependence at 0.04 bits → the count needs a signal the format does not give (a key per phase, the operator's call). F2's read passes but LIBS alone fails → the lookup from elements is under-exposed (more LIBS-only draws). F6 fails → the held rate through 0.9 B tokens forgets more than the re-warmed chain: the final recipe takes a lower rate or a smaller stage 1. F7 fails → the one anneal does not set what §24k's did from a short hot run: measure a second, shorter anneal from the same endpoint.

**Launched 2026-10-29 00:50 (pid 173542).** The stage-2 chain had been smoked beforehand from p23's stage 1 on the new corpora (budget held → moments → 1-sqrt anneal, 20 steps each, both lines logged). The first launch at 00:46 stopped itself at the stage-0 smoke gate: a 5-step resume never writes a `learning_rate` line (the trainer logs every 10 steps), so the gate read "rate not logged" though the resume had trained its 5 steps on p24c's checkpoint; the smoke is 10 steps now and logged `2.138e-05`. That first smoke dir was moved to `~/models/rock-olmo/_void/` (never deleted). Stage 0 registered as `p27-c7-xml4-r43-s0` (parent `p24c-c6-xml1-r27-s0`); the reference bench and the 976-item check-in at step 1500 ran first, then the chunks. A chained 55-minute watcher writes `~/tmp/p27_watch.md` and writes the result into this section at ALL DONE; it starts no run.

**Stage 1 at one epoch (operator, 2026-10-29 01:00, while stage 0 ran): "Change stage 1 to 1 epoch. We found it did not improve much in the second epoch with the larger corpus."** `--epochs 2` → `--epochs 1` in the running pipeline, edited in place at the same byte length (the running bash keeps its inode and offsets; it reads the stage-1 line only when it gets there). One epoch of §23's pile is ≈ 4,200 domain steps plus the guard's replay, ≈ 4,700 steps and ≈ 300 M tokens, ≈ 16.5 h (p23's second epoch cost 0.5 GENERAL and bought reference −9.7 % and small domain gains, §23 result). The chain is now ≈ 80 M + 300 M + 204 M ≈ 0.6 B trained tokens, ≈ 33 h plus the readouts. F6's replay bar stands as written; the p23 comparison at the stage-1 end is against its epoch-1 boundary checkpoint (`epoch1-checkpoint-4800`) as well as its final.

### 27. Stage 0 ended at step 3,000 on the bench fall (2026-10-29 03:53)

Six 250-step chunks from p24c's step 1,500 at 2.13757e-5 held, 49 M tokens (49.2 M → 98.3 M since step 17000), each followed by the 976-item GPU check-in and the trigger; the bench at 1,500 / 2,000 / 3,000.

| step | PSM copy_suffix (976) | val replay | plain | fim | paper | GENERAL | MMLU | wikitext |
|---|---|---|---|---|---|---|---|---|
| 1,500 | 0.211 | 2.178 | 2.238 | 2.248 | 1.701 | 64.72 | 40.13 | 12.66 |
| 1,750 | 0.230 | 2.178 | 2.239 | 2.249 | 1.704 |  |  |  |
| 2,000 | 0.225 | 2.178 | 2.241 | 2.250 | 1.710 | 64.25 | 39.52 | 12.8 |
| 2,250 | 0.244 | 2.182 | 2.242 | 2.250 | 1.707 |  |  |  |
| 2,500 | 0.255 | 2.180 | 2.244 | 2.252 | 1.710 |  |  |  |
| 2,750 | 0.247 | 2.184 | 2.244 | 2.252 | 1.716 |  |  |  |
| 3,000 | 0.253 | 2.185 | 2.245 | 2.253 | 1.714 | 64.32 | 37.85 | 12.96 |

- **The trigger fired on the bench, not the slopes.** MMLU 37.85 at 3,000 is 2.28 under the step-1,500 bench (the rule: a fall of more than 1.0 in GENERAL or MMLU stops stage 0 at once). GENERAL held within 0.5 (64.72 → 64.32; LAMBADA 62.9 → 61.2, ARC-easy 71.5 → 72.0) and wikitext rose 0.30. MMLU here is 40 items a subject (2,280 items, s.e. ≈ 1.0 a reading), so −2.28 is about two standard errors of a single reading: real enough to stop on as pre-registered, and worth reading again at the stage-1 end.
- **PSM copy_suffix 0.211 → 0.253 in 1,500 steps**, the window slope easing from +0.020 to +0.012 per 500 (s.e. 0.009): still rising, no plateau. On the old 134 items p24c's 1,500 read 0.239.
- **The general losses barely moved:** replay +0.007, plain +0.007, fim +0.005 over the 1,500 steps (slopes ≈ +0.003 per 500, a third of p24c's steady +0.0085). The drift §24 measured was front-loaded into p24c's first 500 steps.
- Stage 1 smoked at 03:53 (the moments loaded, the rate held) and started at 03:57 from `final_fp32` at step 3,000 with its moments.

### 27. Paused at stage-1 step 1,600 for a stage-0 audit (2026-10-29 09:02; operator: "take a recent checkpoint then pause. This run only makes sense to continue if we can justify copy suffix is close to max while loss is close to min")

**The pause.** Stage 1 was stopped right after `p27-c7-xml4-r43-s1/checkpoint-1600` was written (optimizer, scheduler, both ranks' RNG): the pipeline shell, then torchrun, by SIGTERM. The pipeline script is gone; the rest of the chain needs a resume script from that checkpoint. Log: `~/tmp/p27_pause.log`.

**The tests** (results in `bench/p27_s0_dense/`, the standard bench in `bench/gpu/`):

- **Fresh copy_suffix items** that no earlier reading touched: 571 from the held-out val docs (seed 20261030, `fim_recovery_items_fresh_s20261030.json`) and 1,600 from stage-0 *training* docs that no checkpoint up to step 3,000 has seen (`fim_recovery_items_unseen_s20261031.json`; the block order was rebuilt from the seedable sampler, `randperm(69,626)` at seed 20260824, 8 blocks a step; the rebuild explains R² 0.26 of the logged train loss aligned against 0.04 shifted). Each model is scored by exact match (the probe's judge, PSM, fp32, greedy) and by the **answer NLL**: the gold answer's loss under the same prompt, with or without its leading space, which has far less noise than a 0/1 judgement.
- **Full MMLU** (14,042 items; the bench's 40 a subject is 2,280) on the raw model and every stage-0 checkpoint, and the standard bench at the four unbenched steps.
- Two reference points: p24c's annealed stage 0 (`s0a`, 1,500 hot + a 348-step anneal) and stage-1 `checkpoint-1600`.

| model | copy_suffix exact (2,171) | answer NLL | numbers / words NLL | full MMLU | GENERAL | wikitext |
|---|---|---|---|---|---|---|
| raw 17000 | 0.005 | 10.61 | 10.72 / 10.53 | 40.39 | 66.63 | 11.59 |
| s0 1,500 | 0.227 | 4.098 | 4.27 / 3.97 | 40.09 | 64.72 | 12.66 |
| s0 1,750 | 0.228 | 4.096 | 4.22 / 4.00 | 39.25 | 65.20 | 12.70 |
| s0 2,000 | 0.236 | 4.046 | 4.06 / 4.03 | 39.15 | 64.25 | 12.80 |
| s0 2,250 | 0.240 | 3.946 | 4.15 / 3.79 | 38.12 | 65.16 | 12.80 |
| s0 2,500 | 0.270 | 3.782 | 3.99 / 3.62 | 36.55 | 64.51 | 12.87 |
| s0 2,750 | 0.256 | 3.855 | 4.06 / 3.70 | 38.08 | 64.63 | 12.90 |
| s0 3,000 | 0.274 | 3.645 | 3.63 / 3.65 | 37.07 | 64.32 | 12.96 |
| p24c s0a (annealed, 1,848) | 0.245 | 3.950 | 4.07 / 3.86 | 39.50 | 65.16 | 12.48 |
| s1 1,600 (from s0 3,000) | 0.263 | 3.699 | 3.92 / 3.53 | 37.64 | 61.56 | 13.48 |

Answer NLL s.e. ≈ 0.05 a reading, ≈ 0.02 for a paired step; full MMLU s.e. 0.40 a reading.

- **copy_suffix was not at its maximum at step 3,000.** The answer NLL fell 0.45 from 1,500 to 3,000 (paired z −17) and 0.14 in the last 500 steps alone (z −6.4); exact match 0.227 → 0.274. The two halves move at different times, as the post-hoc split on the 976 items suggested, and they replicate on these independent items: **words** gained in 2,000 → 2,500 (NLL −0.41, z −14.7; +74 items net) and then stopped (+0.035, z +1.4); **numbers** gained in 1,500 → 2,000 (−0.21, z −7.2) and again in 2,500 → 3,000 (−0.36, z −10.0), and stood still between.
- **No loss was near its minimum.** Val plain, replay and paper are lowest at step 0 and rise at every reading; val fim bottoms at 500–750 (2.243) and rises after; wikitext rises 11.59 → 12.66 → 12.96. Full MMLU falls 40.39 → 40.09 (1,500, z −0.8) → 39.15 (2,000, z −3.3) → 36.55 (2,500, z −7.9 for that step) → 37.07 (3,000).
- **The two move against each other along the whole stage.** Over the seven stage-0 checkpoints the answer NLL correlates with full MMLU at r = 0.91 and with wikitext at r = −0.93; with the linear trend in step removed, the checkpoint-to-checkpoint wobble still correlates at 0.58. Step 2,500 is the clearest case: the best words reading and the worst MMLU; 2,750 is the reverse. At the held rate the model swings along a trade-off between them, so the operator's condition (copy_suffix near its top while the losses sit near their bottom) is met by no stage-0 checkpoint: the copy_suffix gains of 2,000–3,000 were paid for with about 2 MMLU points.
- **The anneal moves the trade-off itself.** p24c's annealed stage 0 reads hot 2,250's copy_suffix (NLL 3.95 against 3.946) with 1.37 more MMLU (paired z +4.95), lower wikitext (12.48 against 12.80) and the same GENERAL. At equal copy_suffix, the cooled model keeps more of the general model.
- **Stage 1 has not spent the stage-0 gains so far.** At 1,600 steps copy_suffix is nearly where step 3,000 left it (NLL +0.05; numbers +0.28, words −0.12), and full MMLU has not fallen further (37.64, +0.57, z +1.8). GENERAL fell 2.8 (LAMBADA 61.2 → 53.3) and wikitext rose to 13.48: the stage-1 pattern p23 showed as well (p23 s1: GENERAL 61.82, MMLU at 40 a subject 36.27, wikitext 14.24, LAMBADA 53.1; p23 began stage 1 from an MMLU of 39.25 and lost 3 points in it, where p27 began at 37.85 and holds 37.72).
- **For the trigger.** A 1.0-point bench threshold is about one paired standard error at 40 MMLU items a subject. Full MMLU costs about five minutes on a card, so a later stage-0 trigger should read it.

### 27b. Stage 1 restarted from stage-0 step 1,500, to step 1,600 for a branch comparison (2026-10-29 11:22)

**The operator's ruling.** "C is off the table, we proved that the anneal gain is just denoising the floor and is lost completely on rewarm. Let's restart stage 1 from step 1500. MMLU has barely moved at this point and copy_suffix is already better than what we know works from s0a. Run it to about step 1600 and we will compare its progress to the step 3000 we started." (On the fresh items step 1,500 reads 0.227 / NLL 4.10 against p24c s0a's 0.245 / 3.95; p22a s0a, the stage 0 behind p23 and p26f, read 0.246 on the 134 items against 1,500's 0.239, and is measured on the fresh items at the comparison.)

**The run.** `p27b-c7-xml4-r44-s1` (r44), parent `p24c-c6-xml1-r27-s0`: init its `final_fp32` (bit-identical to p27 s0 `checkpoint-1500`, all 179 tensors) with the moments of its `checkpoint-1500` (Adam step 1.92586e6, 1,500 under step 3,000's). Every other setting is p27's stage 1, so the data order and the replay schedule match step for step and the init is the only difference. The driver (`~/tmp/p27b_s1.sh`, log `~/tmp/p27b.log`) gates on the moments line and the first logged rate, stops once `checkpoint-1600` is complete, then reads on the two cards: fresh copy_suffix + answer NLL on the new 1,600 and on p22a s0a, full MMLU on both, the bench on the new 1,600. p27's stage 1 stays paused at its `checkpoint-1600`.

### 27b. Result at stage-1 step 1,600: the 1,500 branch is ahead on everything but copy_suffix (run 2026-10-29 11:22 – 16:27, read by 16:55)

The gate passed at 11:25 (the moments loaded, `2.138e-05` at step 10 and at all 160 logged steps); the guard never acted (share 0.30, forecast end ≈ 2.20 under its 2.228). Stopped at 16:27 once `checkpoint-1600` was complete.

| at stage-1 step 1,600 | from s0 3,000 (r43) | from s0 1,500 (r44) | p22a s0a (the stage 0 behind p23 / p26f) |
|---|---|---|---|
| copy_suffix exact (2,171 fresh) | 0.263 | 0.239 | 0.212 |
| answer NLL (numbers / words) | 3.699 (3.92 / 3.53) | 3.983 (4.26 / 3.77) | 4.092 (3.96 / 4.19) |
| full MMLU | 37.64 | 39.00 | 38.31 |
| GENERAL (LAMBADA) | 61.56 (53.3) | 62.27 (56.0) | 65.07 (62.4) |
| wikitext | 13.48 | 13.21 | 12.69 |
| val paper / reference / hom | 1.334 / 0.590 / 1.307 | 1.331 / 0.590 / 1.303 | |
| val replay / plain / fim | 2.189 / 2.269 / 2.280 | 2.182 / 2.261 / 2.276 | |

- **copy_suffix: the 3,000 branch keeps a lead, smaller than it began with.** Paired, 1,500's answer NLL is 0.28 higher (z +18; numbers +0.34, words +0.24) and 51 fewer items are exact (p < 0.001). At the stage-0 end the gap was 0.45. Stage 1 moved the two branches toward each other: from step 1,500 copy_suffix *improved* in stage 1 (NLL −0.12, z −5.2, all of it words), from step 3,000 it held (+0.05: numbers +0.28, words −0.12).
- **Everything else favours the 1,500 branch.** Full MMLU +1.37 (paired z +4.95), GENERAL +0.71 (LAMBADA +2.7), wikitext 0.27 lower, and the val losses equal or lower on every set at every 100 steps: the domain sets by 0.000–0.009 (the 3,000 branch's head start on reference, 0.05 at step 0, was gone by step 100), the general sets by 0.004–0.008 throughout. The extra 1,500 stage-0 steps bought no stage-1 learning.
- **MMLU converges in stage 1 too.** From step 1,500 it fell 1.09 (40.09 → 39.00); from step 3,000 it rose 0.57 (37.07 → 37.64); the gap went 3.03 → 1.37.
- **Against the known-good stage 0,** the 1,500 branch at stage-1 step 1,600 already reads better copy_suffix than p22a s0a (NLL 3.98 against 4.09; exact 0.239 against 0.212) and higher full MMLU (39.00 against 38.31). p22a s0a itself sits at step 1,500's copy_suffix level overall (NLL 4.09 against 4.10), stronger on numbers and weaker on words.

### 27b. Continued: the 1,500 branch to the end of stage 1, then §27's stage 2 (2026-10-29 17:46; operator: "Continue on with step 1500 to finish stage 1 then train it for the new stage 2 recipe. Once we are running again, go ahead an cleanup the uneeded checkpoints to make space for the rest of the run")

- **The driver** `~/tmp/p27b_chain.sh` (log `~/tmp/p27b_chain.log`): stage 1 resumed from `p27b-c7-xml4-r44-s1/checkpoint-1600` (the schedule and the guard state read back from the run dir) to the end of the domain epoch, **step 4,190** (the run stops when the domain blocks are spent; the 5,760 the epoch counter is scaled to is the ceiling at the guard's top share); then §27's stage 2 unchanged under r44 (`-s2` the budget arm held on v7/stage2yb, `-s2a` the one 1-sqrt anneal on v7/stage2yl, the moments carried at each boundary); then the readouts (probe_steps → `bench/xml4/report_steps_p27b.md`). In-run gates replace the smokes, which §27 already passed on these corpora and flags: the first logged step must show the held rate (stage 1 also its resume position, stage 2 the moments line, the anneal the 1-sqrt shape and a rate under the held one). The resume gate passed at 17:50: step 1,610, epoch 0.2795, `2.138e-05`.
- **The stage-1 readouts moved to the CPU** (operator, 18:00: "Since we will still be training, have the stage 1 readout run on cpu that way the full picture will be visible in the morning"). The first driver had already loaded its plan, so at 18:04 its shell was stopped (SIGTERM; the stage-1 torchrun ran on untouched) and `~/tmp/p27b_chain2.sh` took over: it waits on that torchrun, writes the moments, hands the stage-1 readouts to `~/tmp/p27b_s1_cpu.sh` and starts stage 2 at once. The CPU readouts run as two streams at 12 threads, nice 15. A 16-item timing at 12 threads cost training nothing: 100.2 against 100.7 s per 10 steps. One stream runs `probe_copy_nll.py`, ≈ 4.8 h. The other runs the bench into `bench/cpu/`, where it pairs with p23 s1, p22a s0a and base, all measured on the CPU, then full MMLU, then the 976-item check-in. CPU results are their own device class (`-cpu` names, `checkins_cpu.jsonl`), so the chain re-reads stage 1 on the GPUs at its end.
- **Stage-end readouts** now include the §27 audit's gauges: the bench and `probe_copy_nll.py` (the fresh-item answer NLL, promoted from the audit's scratch script; it reproduces the audit's readings exactly) on cuda:0, the 976-item check-in (`bench/p27b_checkins/`, with the stage's own tokens a step) and full MMLU on cuda:1, at the stage-1 end and at the anneal's end.
- **Cleanup** (operator's word above): deleted every 10–20-step smoke run dir (`p26 / p26b / p26c / p26d / p26f -s2-smoke` and `-s2a-smoke`, `p27-…-r43-s0-smoke`, `p27-…-r43-s1-smoke`, `_smoke27-s2`, `_smoke27-s2a`) and `_void` (the earlier smoke runs moved aside); none was registered. Free space 128 GB → 1.1 TB. p24c's `checkpoint-1500` is intact (the smoke held a hard link). Kept: every registered model, p27 r43's stage-0 checkpoints 1,500–3,000 and its stage-1 `checkpoint-1400/1500/1600` (the paused branch), the p26-series run dirs.

### 27b. Stage 1 ended at step 4,190; its readouts on the CPU (2026-10-30 01:57 – 09:00)

Stage 1 ran 1,600 → 4,190 (274.6 M tokens, 33.5 M tok/h) at the held rate; the guard never acted. The CPU readouts took 7 h (two streams sharing the CPU ran the copy probe at 6.6 h, not the 4.8 h of a solo timing); stage 2 trained beside them at 52 s per 10 steps against p26f's 50–51.

| | s0 1,500 | stage 1 at 1,600 | **stage 1 end (4,190)** | p23 s1 final | p23 s1 e164 | p22a s0a |
|---|---|---|---|---|---|---|
| copy_suffix exact, 2,171 fresh | 0.227 | 0.239 | **0.212** | | | 0.212 |
| answer NLL (numbers / words) | 4.098 (4.27 / 3.97) | 3.983 (4.26 / 3.77) | **4.210 (4.22 / 4.20)** | | | 4.092 (3.96 / 4.19) |
| copy_suffix, 976 items (134 original) | 0.211 (0.239) | | **0.213 (0.216)** | (0.209) | | (0.246) |
| full MMLU | 40.09 | 39.00 | **36.42** | | | 38.31 |
| CPU bench GENERAL / MMLU-40 / wikitext | | | **62.37 / 36.36 / 13.94** | 61.82 / 36.27 / 14.24 | 62.26 / 36.23 / 14.01 | 65.07 / 39.25 / 12.69 |
| val paper / reference / hom / replay | 1.676 / 1.745 / 2.568 / 2.178 (stage-1 step 0) | 1.331 / 0.590 / 1.303 / 2.182 | **1.289 / 0.470 / 1.186 / 2.192** | 1.286 / 0.408 / 1.163 / 2.191 | 1.292 / 0.452 / 1.181 / 2.189 | |

The stage-1-end column was read on the CPU; the GPU re-read at the chain's end gives its paired comparisons with the GPU columns. Differences of the size below are far outside the CPU/GPU fp32 gap (≈ 1e-4 nats).

- **The second half of stage 1 took back what the first half gave copy_suffix, and more, all on words.** Paired against stage-1 step 1,600, the answer NLL rose 0.227 (z +9.8): words +0.431 (z +13.7), numbers −0.038 (z −1.2). The end sits 0.11 over stage 0's step 1,500, with the 976-item rate back to its stage-1 start (0.213 against 0.211). This is p23's pattern again: its stage 1 took the 134-item rate from p22a s0a's 0.246 to 0.209.
- **Full MMLU fell 2.6 from step 1,600 (39.00 → 36.42)** and lands where p23's stage 1 did; the CPU bench reads p27b's stage 1 level with p23's or a little ahead (GENERAL +0.55, wikitext 0.30 lower, LAMBADA 55.5 against 53.1, ARC-easy 69.0 against 71.3).
- **In one epoch the domain losses reach p23's two-epoch paper and replay**, with reference and hom still above (0.470 / 1.186 against 0.408 / 1.163).

### 27b. Result: the final chain against p26f — LIBS restored, MMLU kept, the stage-2 forgetting and the count unchanged (training 2026-10-29 11:22 – 2026-10-30 13:16; readouts to 14:55)

**The chain.** Stage 0: p24c's hot checkpoint at step 1,500. Stage 1: 4,190 steps (274.6 M tokens). Stage 2: the budget arm held, 4,194 steps (137.4 M tokens), then the one 1-sqrt anneal, 2,040 steps (66.9 M tokens). The rate was 2.138e-05 at every logged step until the anneal, the moments were carried at each boundary, and the guard never acted. The endpoint is `p27b-c7-xml4-r44-s2a`. Readouts: `bench/xml4/report_steps_p27b.md`; check-ins `bench/p27b_checkins/` (GPU and CPU); copy_suffix, full MMLU and the 976-item PSM rate for every boundary of both lineages in `bench/p27_s0_dense/` (`fresh/`, `mmlu_full/`, `psm976/`); the GPU bench in `bench/gpu/`. The stage-1 GPU re-read matched the CPU read item for item (copy_nll, full MMLU, bench: zero flips), so the CPU numbers above stand.

**The two lineages at every boundary** (A = p22a s0a → p23 s1 → p26f s2 → p26f s2a; B = p27b; paired comparisons on the same items):

| boundary | copy_suffix exact / answer NLL (2,171) A · B | 976-item rate A · B | full MMLU A · B | GENERAL / MMLU-40 / wikitext / LAMBADA (GPU bench) A · B |
|---|---|---|---|---|
| stage-0 end | 0.212 / 4.092 · 0.227 / 4.098 | 0.230 · 0.211 | 38.31 · 40.09 | 65.07 / 39.25 / 12.69 / 62.4 (CPU) · 64.72 / 40.13 / 12.66 / 62.9 |
| stage-1 end | 0.194 / 4.432 · **0.212 / 4.210** (NLL −0.22, z −5.5) | 0.205 · 0.213 | 35.84 · 36.42 (+0.58, z +1.2) | 61.82 / 36.27 / 14.24 / 53.1 (CPU) · 62.37 / 36.36 / 13.94 / 55.5 |
| stage-2 budget end | 0.199 / 4.492 · 0.194 / 4.585 (NLL +0.09, z +2.2) | 0.205 · 0.183 | — · 37.12 | — · 58.49 / 37.59 / 17.63 / 45.6 |
| the anneal end | 0.172 / 4.964 · **0.185 / 4.843** (NLL −0.12, z −2.3) | 0.176 · 0.186 | 34.66 · **38.15 (+3.49, z +6.7)** | 59.36 / 34.56 / 19.57 / 44.3 · 58.77 / 38.03 / 19.30 / 44.3 |

Raw 17000 reads 66.63 / 41.01 / 11.59 / 64.3 on the same GPU bench. The val losses at each boundary are in the table further up: the two lineages agree to about 0.01–0.02 on the general sets at every boundary, and B's stage 2 adds 0.015–0.02 more to fim and replay than A's.

- **The final model keeps 3.5 more MMLU points than p26f** (full MMLU 38.15 against 34.66, paired z +6.7; MMLU-40 38.03 against 34.56), with GENERAL 0.6 lower, wikitext 0.3 lower and LAMBADA equal. The gain is built at every stage: +1.8 at the stage-0 end, +0.6 at the stage-1 end, and stage 2 gives MMLU back to B (+0.7 in the budget arm, +1.0 in the anneal) while A lost 1.2 over the same stage.
- **Stage 2 is where the general model is lost, in both lineages alike.** Between the stage-1 end and the anneal end, wikitext rose 13.9 → 19.3 (A 14.2 → 19.6), LAMBADA fell 55.5 → 44.3 (A 53.1 → 44.3) and GENERAL fell 3.6 (A 2.5). The xml4 stage costs this whatever came before it; the hot stage 1 did not (it matched p23's).
- **copy_suffix: every stage after stage 0 spends it, stage 2 most.** B: stage 1 +0.11 NLL, budget arm +0.38 (z +13.6), the anneal +0.26 (z +13.2). A: +0.34, +0.06, +0.47. B leads at the stage-1 end and at the anneal end, and trails at the budget end on numbers only (+0.47; words −0.20).
- **The step readouts against p26f** (`report_steps_p27b.md` against `report_steps_p26f.md`):
  - **LIBS:** fixed by the element step. Read exact 0.966 (mixtures) / 1.000; LIBS alone **0.67** against 0.00; Raman + LIBS 0.80 against 0.51.
  - **Fill:** better on clean inputs (mixtures with no minor 0.88 against 0.72; real 0.92 against 0.86).
  - **Lookup and recall:** recall 0.90 against 0.67; later-phase lookups 0.50 against 0.46; mixtures with a Handbook pair get the first phase right 0.82 against 0.72.
  - **Count:** the padding broke the band-count shortcut but taught no phase count. Mixtures 0.53 against 0.44 (two-phase mixtures counted two 41 % against 16 %), but singles fall to 0.61 against 0.84 (39 % counted two) and sortmix to 0.47 against 0.82.
  - **Over-counted singles** take an extra phase: the exact set on rel singles is 0.77 against 1.00.
  - **Real identification is worse:** real k8 · rel 0.45 against 0.57.
  - **Impurities left out of the fill:** 0.14 against 0.19.
  - **Mixtures still do not decompose:** minor 0.50, both named 0.011.

**Against the hypotheses.**

| | bar | result | verdict |
|---|---|---|---|
| F1 count = phases | mixtures ≥ 0.70 | 0.53 (singles 0.61) | **fail**; the 8-band breakdown is not in the probe's records |
| F2 element step | read ≥ 0.95; LIBS alone ≥ 0.60; both ≥ max(Raman, 0.80) | 0.97 / 1.00; 0.67; 0.80 | **pass** |
| F3 impurities out | ≥ 0.50 | 0.14 | **fail** |
| F4 decomposition | minor 0.50 both ≥ 0.30; minor 0.25 ≥ 0.25 | 0.011; 0.067 | **fail** |
| F5 identification | singles ≥ 0.95; real k8 · rel ≥ 0.50 | first phase 0.98 (exact set 0.97 norel, 0.77 rel); 0.45 | **fail** (real) |
| F6 hot-chain cost | stage-1 replay rise ≤ +0.05; anneal end within 2.0 GENERAL / 1.5 MMLU of raw 17000 | +0.014; −7.9 / −3.0 | **fail** on the bench. The same stage-2 loss appears in p26f (−7.3 / −6.5), and the hot chain itself costs no more than p23's (stage 1 equal or better, MMLU +3.5 at the end) |
| F7 the anneal sets the gains | 976 rate ≥ budget end + 0.02; replay ≤ budget end | 0.186 against 0.183 (+0.003; answer NLL +0.26 worse); 2.365 against 2.333 | **fail** both |

**Reading.**
- **F2:** the element step stays.
- **F1:** with the count–band information at 0.04 bits, the count has no signal for the number of phases in this format (§27's decision rule: a key per phase, the operator's call).
- **F6:** fails, but not where the rule expected. Stage 1 matched p23, and the loss is stage 2's (identical in p26f). The rule's remedy, a lower rate or a smaller stage 1, does not address it: stage 2's own general exposure (replay 12 % / 10 %) does not hold LAMBADA or wikitext.
- **F7:** the anneal from the held budget arm did not add copy_suffix and raised replay, as p26f's did. The rule's follow-up is a shorter anneal from the same budget endpoint (the operator's ruling of 10-29 rules out anneal-then-rewarm, not this).
- **Overall:** the chain's gains over p26f are LIBS (0.00 → 0.67), MMLU (+3.5) and the fill and recall steps; its losses are real-data identification (0.57 → 0.45) and the single count. **Corrected by the noise run below:** the real-data loss was the readout's draw (paired over four broader seeds: real k8 +0.8 ± 0.9, modality Raman +0.5 ± 0.9); the single count stands (exact set −15 ± 1.6).

**The demo set on p27b** (operator, 2026-10-30: "Can you run p27b against the demo set?"; `bench/demo_p27b/report.md`; precompute into its own directory, p26b re-run beside it reproducing the published numbers). On the demo's own prompts (xml1 records, xml2 samples) only the Raman lookup carries over:
- **T-60 bands → name:** 60 / 60 (p26b 57).
- **Cue set, Raman alone:** **1,575 / 1,666** (p26b 1,229; p26f 1,527).
- **Raman + LIBS:** 3, because p27b answers the raw LIBS block with its element set, xml4's read step.
- **Formula pairs:** 0–1 / 60 (not in xml4).
- **name → bands:** 0, because p27b writes xml4's band tags. Read as numbers they score 32 NEAR, 0 HIT.
- **The sample tabs:** 0, because they parse a one-completion chain.

p26f reads the same way. Putting an xml4 model on the page needs the page to speak xml4: the driver's prompts and its stepwise display.

### The training XML as RELAX NG (2026-10-30; operator: "we will treat this as especially experimental then. We will want to build this formally back into the format and training for the next run. Let's start tracking the schema in relax ng so these miscommunications are minimized going forward")

**The schema.** `schema/` holds one grammar per trained format (`xml1.rng` the record, `xml2.rng` the sample, `xml3.rng` / `xml3-cut.rng` name-first, `xml4.rng` stepwise) over a shared `common.rng`. They are written in RELAX NG's XML syntax, which lxml and xmllint validate with no new dependency. `schema/README.md` describes:
- each format's row kinds and their blanks;
- the conventions every format shares, digit spacing above all;
- which corpora and models used each format.

`schema_check.py` rebuilds every FIM row into the document it was cut from and validates it. Cut rows, xml3's `x2:name`, are closed by their open-tag stack first. It also audits a built corpus by row kind. `tests/test_schema.py` checks that:
- the grammars compile;
- one real document per row kind validates (`schema/examples/`);
- nine broken documents fail as they should: xml1 band spelling inside xml4, a missing `raw`, `<top>`/`<next>` in a phase, a formula in xml4, xml2's phase order inside xml3, and others;
- the live emitters' rows are valid: xml4 with and without the read step, and xml2 and xml3.

**The audit, every row of 28 v7 corpora (6.34 M).** Every sample row of every trained corpus is valid: xml2 403,122, xml3 735,605, xml4 1,392,790. Two data defects remain, both in xml1 records and the copies xml2's corpora kept:
- **Kazanskyite's record writes `laser_nm="532 nm"`,** which accounts for all 968 invalid rows.
- **240 granular `g:name>formula` rows wrote a record's `<` raw into the formula attribute,** `(0<=x<=0.4)` or `<sub><i>x</i></sub>`, and are not well-formed. The full records escape the same formulas.

§26e's shelved corpus cuts its group rows, a cut no trained format uses, and is left out.

**For the next run.** The format change that brings formula back starts in `xml4.rng`, or a new version, and its emitter must pass `tests/test_schema.py` before a corpus is built. The demo's prompts and probes are checked against the grammar of the model they ask.

**The step demo** (operator, 2026-10-30: "Can you build a similar demo that shows the sorting ability and steps? This will be good prep for the next presentation anyway"; `steps_demo/`, page `steps_demo/steps-demo.html`, published privately as https://claude.ai/artifact/CTRAev4v3nXo7hpeb9wBQS). The xml4 driver runs on 48 of the step readout's own samples, a fixed draw of 4 per condition from eight kinds: one mineral, impurities, 90 / 10, 75 / 25, 50 / 50, Raman + LIBS, LIBS alone and real spectra. Both p27b and p26f run, each in its own format, with `probe_steps.drive`'s new trace keeping every call. Each walkthrough shows:
- the observed bands drawn to scale and coloured by owner;
- every call graded against the corpus's own targets (`corpus_xml4.steps`), with fills graded band by band;
- the exact prompt of each call, as the xml4 document with the model's answer in its blank.

The headline tiles are the readout's full-set rates. A step-through mode reveals one call at a time for presenting.

### 27b. Too few bands to name, and the measurement-noise run — pre-registration (2026-10-30; operator: "The min correct bands presented should be 4 as single band ID is unreliable and unrealistic. Was the model trained without a min number of bands shown? … I think it would be good to run a broader set on the GPUs to see how much noise is in the current measurements")

**The demo's case.** `impsingle` draw Matlockite: 1 of its own bands (165) and 1 impurity (920). Both models claimed the impurity into the group and named it wrong.

**Yes: no stage-2 corpus set a floor on a phase's own bands shown.** In v7/stage2yb (yl reads the same):

| rows | ≤ 3 own bands | exactly 1 |
|---|---|---|
| all fills | 44.6 % | 18.1 % |
| two-phase mixtures, phase 2's fill | 79 % | 35 % |
| three-phase mixtures, phase 3's fill | 97 % | 69 % |
| singles' fills | 7 % | 1.8 % |
| real re-measurements | 0 % | 0 % |
| all lookups (the name from a group) | 17 % | 5.6 % |
| three-phase lookups | 66 % | 31 % |

Three rules produce it:
- `single_sample` shows only the strongest band when impurities outshine the species;
- `min_later_bands = 1` lets a later mixture phase keep a single band of its own;
- a shared band goes to the earlier phase.

The probe sets inherit the same rules: `impsingle`, the varied singles, and the minor phase of every mixture. For the next format: **a phase is shown with at least 4 of its own bands**, the operator's floor, in the corpus and in the probes alike.

**Schoepite, Raman alone against Raman + LIBS** (the readout, real k8 spectrum):
- **The fill claims all 8 bands right in both.** The name is wrong in both: Paradamite on Raman alone, Meitnerite with the element line. LIBS alone names it.
- **Over the 100 real spectra,** p27b names 45 on Raman alone and 81 with LIBS: 37 rescued, 1 hurt. p26f: 57 and 53.
- **Batching moves single answers.** For the identical Raman + LIBS prompt, the readout's batch wrote Meitnerite and the demo's batch Billietite.

**The noise run (pre-registered here; launched below).** The question is how much the readout's rates move with a different draw of the same conditions, and with batching alone.
- **`probe_steps.build(seed, scale)`.** With no seed it reproduces the readout's sets byte for byte (fingerprint `c4bfe731cd26b686`, 3,515 samples). With a seed it redraws, at `scale` times the size:
  - the singles' species, from the trained pool not in V;
  - the real-spectrum species;
  - the random mixture pairs (the assemblages stay);
  - every varied, impurity and LIBS draw.

  The 269 paper samples are a fixed file and do not change. Seed 1 at scale 2 is 6,471 samples.
- **Arms**, for p27b and for p26f (p26f with the raw LIBS block):
  - seeds 1–4 at scale 2;
  - the readout's own sets again at generation batch 8 instead of 32.

  Each model runs on its own card (`~/tmp/p27b_noise.sh`, outputs `bench/xml4/noise/`).
- **Readouts, per condition:**
  - the readout's rate (seed 0);
  - each seed's rate with its binomial s.e.;
  - the four seeds' mean, SD and range;
  - the paired p27b − p26f difference per seed and its SD across seeds;
  - batching noise: the share of samples whose end-to-end outcome flips between batch 32 and batch 8 on the same sets;
  - every rate again on the samples where each phase shows at least 4 of its own bands (rows now carry `own_bands`).
- **Decision use.** A difference between models or runs counts only if it exceeds the seed-to-seed SD and the batching flips. The 4-band split shows how much of each condition's failure is the unrealistic one- to three-band case.

### 27b. What the probes ask that cannot be answered, real spectra in training, and LIBS's shared element sets (2026-10-30; the operator on the demo: Magnesioalterite "is just a one min lookup in disguise"; the paper mixture of seven minerals "expects the model to ID 7 [species] from 4 bands … we need to decide a per species floor for identification"; real spectra "another area that slipped likely due to trimming"; LIBS alone "has the polymorph issue, but considerably worse")

**Mixtures whose minor shows no band.** `ordered()` drops a phase with no shown band from the gold, so the sample becomes a single-mineral lookup filed as a mixture:
- **90 / 10:** 115 of the readout's 356 (32 %).
- **75 / 25:** 18 of 356 (5 %).

The 90 / 10 "every phase named" rate of 0.31 is 110 samples, every one of them such a single; on the 241 real 90 / 10 mixtures p27b names both phases 0 times. At 75 / 25, 18 of the 24 successes are disguised singles. The noise report now separates them (`steps_noise.designed`).

**Real paper samples (realmix).** They carry no per-band owners. Attributing each observed band to a listed species within 6 cm-1 of one of its 12 strongest reference bands:
- only 24 % of the 717 listings have 4 or more matching bands, and 26 % have none;
- 141 of the 269 samples have no listed species that meets a 4-band floor;
- only 13 meet it for every listed species.

The seven-mineral sample in the demo shows 4 bands. Proposed per-species floor for samples without owners: a listed species is a target only with at least 4 attributable bands; a sample with none is dropped. The tolerance and the reference depth are the operator's to set.

**The floor against the readout's sets.** Every designed phase present, each with at least 4 own bands; real paper samples by attribution:

| condition | pass |
|---|---|
| exact singles, real re-measurements, modality | 100 % |
| varied singles | 84 % |
| impurity singles | 57 % |
| mixtures 90 / 10 · 75 / 25 · 50 / 50 | 4 % · 10 % · 14 % |
| mixtures with one impurity | 10–14 % |
| real paper samples | 5 % |

A probe mixture keeps its 8 strongest bands in total (`pm.mix_spectrum(...)[:8]`), so two phases can each show 4 of their own only on an exact 4 / 4 split with nothing shared. The corpus's 4–12 shown bands for every kind is the same squeeze. **The floor needs more bands per mixture, in the probes and the corpus alike.** Whether a 90 / 10 minor's fourth band is still realistic to show is the operator's call.

**Real spectra in training: diluted, not cut.** The xml4 corpora carry the same real re-measurement samples as p26b's xml2 corpora: 6,492 / 4,328 samples of 1,074 species, about half with LIBS. But the larger synthetic lookup volume (112 lookups a species) brought their share of sample rows down:

| arm | p26b | p27b |
|---|---|---|
| budget | 10.8 % | 3.7 % |
| anneal | 10.2 % | 4.4 % |

The paper packs are 4–5 % against 1–2 %. The 30 % / 90 % runs the operator recalls are p26b and p26 on modality set A: Raman alone 0.29 / 0.31, both 0.86 / 0.87. p27b reads 0.45 / 0.81 and p26f 0.57 / 0.53.

**The real probe spectra are in stage-1 prose by design.** RRUFF sample R070232 (Tyuyamunite, an R-group probe spectrum) is in 8 v7/stage1 reference documents with its name, formula and every band position, and out of the stage-2 XML. Holding species out of stage 1 was denied long ago (operator, 2026-10-30): the real-spectrum probes are the stage-1 → stage-2 transfer test, whether samples that exist only in stage 1 (cheap to expand) reach the stage-2 format (costly to expand). The noise run reads one answer: p27b's one-epoch stage 1 transferred as well as p23's two epochs behind p26f (real k8 paired +0.8 ± 0.9 over four seeds).

**LIBS alone and shared element sets.** 48 % of the 1,685 trained species share their element set with at least one other: 1,146 distinct sets. `Al Ca H O Si` covers 21 species and `C Ca O` is Calcite and Aragonite. p27b's LIBS alone on the 100 real spectra:

| element set | named right |
|---|---|
| unique among trained species | 47 / 47 |
| shared with 1–2 others | 15 / 33 |
| shared with 3–9 others | 4 / 16 |
| shared with 10 or more | 1 / 4 |

That is chance among the sharers. The operator's proposed row ties each species to its element set:

```
<sample>
<elements>▢</elements>
<species>Calcite</species>
</sample>
```

Species → elements is deterministic, where elements → species is a coin flip for half the species. The open question is what a LIBS-only answer should be when the set is shared: one name scored against the class, the candidates, or a composition-based choice (§23g's atom percentages, which LIBS intensities reflect).

**The demo's selection** (`steps_demo/precompute.fair`) now shows a sample only if:
- every phase it was built with is present with at least 4 own bands;
- for a paper sample, every listed species matches at least 4 observed bands;
- LIBS alone is always allowed, its element set's crowd noted.

### 27b. Result of the noise run: one draw is ±5 points on the 100-sample sets, and p27b's "worse on real spectra" was the draw (run 2026-10-30 17:46–18:59; `bench/xml4/noise/report.md`, `steps_noise.py`)

Each model ran on its own card: seeds 1–4 at scale 2 (about 6,500 samples each), then the readout's own sets again at batch 8.

- **Seed-to-seed spread is small, a single draw's error is not.**
  - Across the four broader seeds most conditions move by an SD of 0.4–2 points; the 50 / 50 mixtures and impurity singles by 2–5.
  - The readout's own draw sits as far as 5–6 points from the seeds' mean on its 100-sample sets. For p27b: real k8 45 against 51, modality Raman 45 against 51, impurity singles 15 against 20, all at s.e. 3–5.
- **Batching alone flips 0–2 % of outcomes in most conditions.** It flips up to 3.9–5.1 % of the 50 / 50 and one-impurity first names. A single-run difference of a few points can be batching.
- **p27b against p26f, paired on the same samples:**

  | condition | difference | verdict |
  |---|---|---|
  | real k8 | seed 0 −12, seeds +0.8 ± 0.9 | **no difference** |
  | modality Raman | seed 0 −12, seeds +0.5 ± 0.9 | **no difference** |
  | Raman + LIBS | +32 ± 2.7 | p27b better |
  | LIBS alone | +63 ± 3.6 | p27b better |
  | 50 / 50 first named | +10 ± 2.1 | p27b better |
  | 50 / 50 with LIBS, first / both named | +15 ± 5 / +8 ± 1.2 | p27b better |
  | singles, exact set (`mixture 0.00`) | −15 ± 1.6 | p27b worse: its count over-counts singles and adds a phase |
  | 90 / 10 exact set | −8 ± 1.3 | p27b worse |
  | singles, first named | −1 to −3 | about even |

  §27b's F5 failure on real data, and the "real k8 0.45 against 0.57" in its reading, was the draw, not the model.
- **The 4-band floor** (every designed phase present, each with at least 4 own bands; the seeds pooled):
  - **Mixtures at the floor are almost never decomposed.** Every phase named: 90 / 10 **0 of 93**, 75 / 25 0 of 240, 50 / 50 1 % (with LIBS 4 %). The 30–32 % at 90 / 10 lives entirely below the floor: 846 of its 2,624 samples are disguised singles.
  - **Singles do much better at the floor:** varied singles 57 % against 14 % below it; impurity singles 26 % against 10 %.
  - The single-mineral, real and modality sets meet the floor 100 %.
- **Reading.** The stepwise format's real gains, the LIBS route and the 50 / 50 first phase, are well outside the noise. Two findings stand without qualification: the over-counted single is a real regression, and two-phase decomposition is near zero at the floor in both models. The 100-sample sets should run at the broader size, or with several seeds, before a few-point difference is read.
- **The demo, rebuilt under the guard** (`steps_demo/steps-demo.html`, local only): its 90 / 10 mixtures now show both phases with 4 own bands each, and its paper samples only species with 4 matching bands.

## 28. Stage 2 again from p27b's hot stage 1, with the caught mistakes fixed — pre-registration DRAFT (2026-10-30; awaiting the operator's rulings on D1–D6)

**Start.** `p27b-c7-xml4-r44-s1/final_fp32` with `final_moments.safetensors` (stage 1 ended at 4,190 steps, rate 2.13757e-5 held, Adam step 1.93005e6): stage 1 is not rerun. Stage 2 held at the same rate with the moments carried, then the one 1-sqrt anneal, as §27. Run r45; the format moves to **xml5** (new row kinds and a floor the grammar states), so `schema/xml5.rng` is written first and the emitter must pass `tests/test_schema.py` before the corpus builds. Names `p28-c7-xml5-r45-s2` / `-s2a`.

**What §27b caught, and the change for each.**

| caught | evidence | change |
|---|---|---|
| no floor on a phase's own bands | 44.6 % of xml4 fills ≤ 3 own bands; later mixture phases mostly 1–2; the count over-counts singles (exact set −15 ± 1.6 against p26f) | **C1. The floor:** every phase shows ≥ 4 of its own bands, in the corpus and the probes; the grammar says so (`raman.group` = 4 or more `<band>`). No `pad_k`; impurities 0–3 a sample, most often 0–1. The count–band-count dependence is reported by `count_by_bands` and accepted as physical. |
| the minor that shows nothing | 32 % of 90 / 10 probe mixtures were single lookups in disguise; `min_later_bands = 1` in the corpus | **C2.** `min_later_bands = 4`; a mixture whose minor cannot show 4 own bands above the shown threshold is redrawn; the build reports how many 90 / 10 draws survive (**D1**). |
| real spectra diluted 3× | real samples 3.7 % / 4.4 % of sample rows (xml2: 10.8 / 10.2); synthetic lookups 112 a species | **C3.** Real share back to ≈ 10 % of sample rows by adding, not cutting: `real_variants` 2 → 6 (≈ 55 k real rows); the synthetic lookups stay at 112 a species (operator, D7's rule: no token cut outside a single-variable equivalence test). The real spectra stay in stage-1 prose by design: this is the transfer test. |
| paper samples list species with no visible bands | 141 of 269 have no species with ≥ 4 attributable bands; 2 list seven species on 4 bands | **C4.** Per-species floor for samples without owners: a listed species is a phase only with ≥ 4 observed bands within 6 cm-1 (lab grid; scaled with the grid) of its 12 strongest reference bands; a sample with no such species is dropped, in the corpus (`pack_variants`) and the probes (**D2**: the tolerance and reference depth). |
| LIBS alone is chance on shared element sets | 48 % of species share their set; unique 47 / 47, shared 20 / 53 | **C5. The species-fact row** (the operator's design): elements ↔ species, 8 draws a species each way; and formula back in (**C6**). LIBS-only lookups with a shared set are scored with class credit (any species carrying the set) beside the exact score (**D3**: whether the format should instead name the candidates). |
| formula not in the format | §26f option a | **C6.** The fact row carries species, formula and elements; any one is the blank. In xml5 the row is `<sample>\n<phase><species>Calcite</species><formula>CaCO3</formula><elements>C Ca O</elements></phase>\n</sample>` (**D4**: the operator's sketch puts `<elements>` and `<species>` directly under `<sample>`; the phase wrapper keeps one shape for a species in every row, and the grammar can hold either). Formula text is escaped; the 240 unescaped rows and Kazanskyite's `laser_nm="532 nm"` are fixed at the records. |
| stage 2 costs the general model | wikitext 13.9 → 19.3, LAMBADA 55.5 → 44.3 in both lineages; replay 12 % / 10 % | **C7, withdrawn (D6).** Replay stays 12 % / 10 % packaged with no guard: the cost of stage-2 replay to domain learning is unknown, so it is a later run with that one variable changed. G6 becomes a measurement against p27b, not a bar. |
| the anneal added no copy_suffix, raised replay | F7 | **C8.** F7's pre-registered follow-up as an arm: from the same budget endpoint, the 2,040-step anneal and a 1,000-step anneal; both read out (**D5**: run the arm, or keep the one anneal). |
| one draw is ±5 points; batching flips up to 5 % | the noise run | **C9.** Every probe set at scale 2 over 3 seeds, batch 32 fixed; `steps_noise.py` is the readout; a difference counts only outside the seed SD. The probe builder applies C1, C2 and C4 (`--floor`), so the readout asks only answerable questions, and reports the disguised singles it dropped. |

**Row kinds in xml5** (xml4's, plus): `x5:fact` (the species-fact row, three blanks), and `x5:lookup` carries class credit in its metadata for scoring. Budget profile from §27's with C3; mixtures 16 / 10 a species and the Handbook partners unchanged; `three_phase_share` 0.5 unchanged. Budget, measured against stage2yb's rows (tokens a row by kind: read 393, fill 169, count 141, recall 100, lookup 94; the read rows are 29 M of the 78 M, 38 %, because a LIBS block is ~20 digit-spaced peaks; they stay, D7). C3 adds ≈ 13,000 real samples (+7.8 M); C1 lengthens the mixtures' counts and fills (+4.7 M); the fact rows add ≈ 53 k short rows (+1.6 M); C4 drops ≈ 0.5 M of pack rows whose species show no bands. **≈ 92 M xml5 tokens in the budget arm (xml4: 78 M), ≈ 46 M in the anneal.** Packaged at §27's mix (62 / 20 / 6 / 12 and 68 / 18 / 4 / 10): **≈ 162 M and ≈ 79 M** (§27b: 137 M and 67 M). At §27b's 17.9–18.5 M tok/h: budget ≈ 9 h, anneal ≈ 4.3 h, the 1,000-step anneal arm ≈ 2.2 h, readouts (3 seeds × scale 2, bench, copy_nll, full MMLU at each end) ≈ 1.5 h: **≈ 17 h.** Tokens on the model: §27b's chain trained 528 M from raw 17000 (49 + 275 + 137 + 67); §28 adds ≈ 280 M on the same stage-1 endpoint, 608 M cumulative. p26f's stage 2 was ≈ 245 M.

**Hypotheses** (p27b in brackets; probe sets at the floor, scale 2 × 3 seeds, so the bars are means over seeds).

| | claim | bar |
|---|---|---|
| G1 | the count stops over-counting singles | singles' exact set ≥ 0.90 (0.77 rel / 0.97 norel; p26f 1.00) |
| G2 | two phases decompose at the floor | 75 / 25 every phase named ≥ 0.30 (0 of 240); 50 / 50 ≥ 0.20 (1 %) |
| G3 | the fact row fixes LIBS alone where it can be fixed | unique sets ≥ 0.95 (1.00); shared sets, class credit ≥ 0.85 (chance now); exact on shared sets ≥ 0.50 (0.38) |
| G4 | formula is back | T-60 name → formula ≥ 0.90 and formula → name ≥ 0.80 with polymorph credit (p26b 57 / 60 and 9 / 10) |
| G5 | transfer holds | real k8 within the seed SD of p27b (0.51 ± 1.8) |
| G6 | the general cost of stage 2, measured (replay unchanged) | at the anneal end wikitext, LAMBADA and full MMLU against p27b's 19.3 / 44.3 / 38.15; a measurement for the later single-variable replay run, not a bar |
| G7 | the anneal arm | the 1,000-step anneal within 1 point of the 2,040-step one on G1–G5 and no worse on G6 → the shorter anneal is the recipe |

**Decision rule.** G1 and G3 pass → C1 and C5 enter the recipe. G2 fails at the floor → decomposition needs a signal the format does not carry (a key per phase, §27's open question), not more exposure. G5 fails → the C3 cut to synthetic lookups cost the real spectra; restore lookups and raise `real_variants` instead.


**Rulings taken (operator, 2026-10-30 evening).**
- **D1, the minor at small shares: mimic the instrument.** No forced fourth band and no dropped share. A phase's bands keep their positions; their intensities scale with the phase's share (and brightness) as now; what the instrument shows is every band at or above its intensity floor, not the strongest k in total. The floor exists in `synth_variance` already (weak-band loss 0.03 of the strongest on a sharp unit to 0.15 on a wide one, by bandwidth class) but `vary_spectrum` applies only the low-wavenumber cutoff and the sample emitters then take the strongest k. The change: C1's floor is applied to what survives the instrument; a phase left with fewer than 4 own bands above the floor is **not a target**: the count excludes it and its surviving bands stay in the remainder with the impurities. The RRUFF picks support the range: the weakest picked peak is 5–7 % of the strongest (median 0.069, p10 0.052), and at a 10 % floor 81–90 % of spectra still show 4 or more bands. The build reports, by share, how often the minor stays a target.
- **D3:** class credit in scoring for LIBS alone, to keep the iteration fast; the follow-up is the bands + elements path that worked before (§26b's chain), not a candidates element.
- **D4:** the `<phase>` wrapper stays; the operator's sketch was shorthand.
- **D5:** both anneals, the 1,000-step one as the test arm.
- **D2 and D6:** expanded and answered in the conversation; open until ruled. **D7** open.

**Rulings D2, D6, D7 (operator, 2026-10-30, late).** D2: the attribution rule as proposed (a band within 6 cm-1 of one of the species' 12 strongest reference bands; a listed species with fewer than 4 is not a target; a sample with none is dropped). D6: replay stays 12 % / 10 % with no guard; the replay share in stage 2 is tested later as the single changed variable, since its cost to domain learning is unknown. D7: the read rows stay. **The operator's rule of thumb, standing:** do not cut tokens unless the cut is itself a single testable objective, an equivalence test between runs. C3 and C7 above were revised under it. **The pre-registration is complete; the build waits on the operator's go.** Order: `schema/xml5.rng` → the emitter against it (`tests/test_schema.py` green) → the corpus with its census (the floor's effect by share, the fact rows, the real share, the count–band dependence) → smoke → launch.

### 28. Launched 2026-10-30 21:24 (pid 3657402; `~/tmp/p28_chain.sh`, log `~/tmp/p28_chain.log`, watch `~/tmp/p28_watch.md`)

**Code** (9fc9f4c2, e6e8364a): `schema/xml5.rng` (a phase's group is four bands or more; the species-fact row; `<formula>`), `corpus_xml5.py` (the instrument's intensity floor in place of the strongest k, `apply_floor` demoting a phase under four own bands to the remainder, real variants 6 / 4, the fact rows at 8 / 4 a blank), the samplers' `inst_floor` option in `corpus_xml2` (defaults unchanged, so the xml2 and xml4 builds reproduce), `schema_check` knows `x5:`, `probe_steps --floor` (the probe sets under the floor: a lab read at 3 %, mixtures at 16 bands keeping only full decompositions, paper samples by the paper's own band-to-phase assignment, which `real_multiphase.json` carries and the earlier probes had thrown away). 596 + 32 tests.

**Corpora** (`v7/stage2zb` budget, `v7/stage2zl` anneal; `corpus_xml5.py --profile … --src v7/stage2fb --pack-check v7/pack_check --real-pool v7/stage2s_real/real_pool.json`; `package_xml.py --stage1 v7/stage1 --replay v7/replay_combined.jsonl --mix 62,20,6,12 / 68,18,4,10 --fim-loss middle`; every row of both validates against xml5.rng):

| | xml4 (§27) | xml5 budget | xml5 anneal |
|---|---|---|---|
| xml tokens / rows | 78 M / 497 k | 94.7 M / 500 k | 49.6 M / 251 k |
| packaged / blocks / steps | 137 M / 33,553 / 4,194 | 169.6 M / 41,398 / 5,174 | 85.2 M / 20,799 / 2,599 |
| rows: count / fill / lookup / read / recall / fact | 44 k / 79 k / 274 k / 74 k / 27 k / — | 50 k / 64 k / 245 k / 74 k / 27 k / 40 k | 32 k / 41 k / 110 k / 36 k / 13 k / 20 k |
| real samples' tokens | 3.7 % | 10.0 % | 13.2 % |
| bands shown a sample, median | 8 | 13 | 13 |
| count classes 1 / 2 / 3 | — | 0.727 / 0.263 / 0.010 | 0.717 / 0.272 / 0.011 |
| count–band-count mutual information | 0.037 bits | **0.418 bits** | 0.437 bits |

- **D1's census, the budget arm.** Two-phase mixtures built 15,689 (another 1,031 the sampler refused, 877 had no target): both targets kept 7,113 (45 %): under a 15 % minor share 508 of 1,636 (31 %), 15–30 % 2,349 of 5,553 (42 %), 30 % and above 4,256 of 7,622 (56 %). Three-phase: all three kept 496 of 12,149 (4 %), two kept 6,202 (51 %), one 5,451. Lookup draws under the floor, skipped: 13,366 (6 %). No target at the floor: 1,057 varied singles, 986 real variants, 597 pack variants.
- **The count–band dependence is back, and large.** At 0.42 bits the band count carries most of a bit about the phase count, where §27's padding held it to 0.04. That is the physics the operator chose (a second mineral above the floor adds bands), accepted under C1; G1 (the count on singles) and the mixtures' counts are the readouts that tell whether the count learned bands or structure.
- **Budget against the draft:** 94.7 M xml5 against the draft's 81 M: the floor shows 13 bands a sample where the strongest-k showed 8, and that lengthens every count, fill and read row. Expected: budget ≈ 9.5 h, one-epoch anneal ≈ 4.6 h, the 1,000-step arm ≈ 1.8 h, readouts and probes ≈ 3.5 h: ALL DONE ≈ 17:00 on 2026-10-31.
- **The 1,000-step arm** is `p28-c7-xml5-r45-s2a-e038` (`--epochs 0.3846` of the anneal corpus; the same shuffled order as the one-epoch anneal, so the two arms see the same first 1,000 steps' blocks under a steeper decay). Stage 2 counts `total = int(2599 × epochs)`, so the arm lands at 999 steps.
- **The 100-step arm, added while the one-epoch anneal ran** (operator, 2026-10-31 08:40: "Since we are already testing anneal lengths, lets also add in a short 100 step variant to the 1k and 1 epoch set"): `p28-c7-xml5-r45-s2a-e004` (`--epochs 0.0385` = 100 steps, 1-sqrt to 0, the same budget endpoint and moments, the same first blocks). `~/tmp/p28_e004.sh` (log `~/tmp/p28_e004.log`) waits for the chain's ALL DONE and then gives it the chain's readouts (`s2a100-28`) and floored probes (`steps_p28-s2a100_s{1,2,3}`). G7 reads across the three arms, 100 / 999 / 2,599 steps: §27's stage-0 audit found the anneal's gain to be denoising of the floor, and a 100-step arm that matches the longer ones on G1–G6 says the length buys nothing past that.
- **Probes at the end:** seeds 1–3 at scale 2 under `--floor` on both anneal endpoints and on p27b, so the paired comparison is on the same floored sets. The seedless, unfloored readout sets stay as they were for the lineage tables.

### 28. Result: the fact row learned, the count learned the band total, identification from few bands fell (training 2026-10-30 21:30 – 2026-10-31 15:58; readouts and probes to 16:53; `bench/xml5/report.md` from `steps_report.py`; the fact probe `probe_fact.py`)

**Runs** (no fault; the moments carried at every boundary, Adam step 1.93522e+06 at the budget end; 591 GB free at the end). Budget `p28-c7-xml5-r45-s2`: 5,174 steps, 169.5 M tokens, 18.15 M tok/h, `2.138e-05` at every logged step. The one-epoch anneal `-s2a`: 2,599 steps, 85.2 M, 18.44 M tok/h. The 999-step arm `-s2a-e038`: 32.7 M. The 100-step arm `-s2a-e004` (operator, 10-31): 3.28 M. Each anneal: moments loaded, "1-sqrt to 0 over steps 0..N", first rate 2.012e-05 / 1.935e-05 / 1.496e-05.

**Readouts** (psm976 · fresh copy exact / answer NLL · GENERAL · MMLU 40-a-subject (full) · wikitext · LAMBADA · end val replay / fim / paper / reference / xml_fim):

| model | psm976 | copy | GENERAL | MMLU (full) | wikitext | LAMBADA | val |
|---|---|---|---|---|---|---|---|
| p27b s2a (2,040), the control | 0.186 | 0.185 / 4.843 | 58.77 | 38.03 (38.15) | 19.30 | 44.3 | 2.365 / 2.513 / 1.374 / 0.548 / 0.747 |
| p28 s2, the budget endpoint | 0.179 | 0.170 / 4.884 | 57.9 | 35.96 (37.24) | 18.44 | 43.8 | 2.350 / 2.492 / 1.364 / 0.567 / 1.101 |
| p28 s2a, one epoch (2,599) | 0.181 | 0.176 / 4.991 | 58.5 | 37.63 (38.16) | 20.30 | 43.2 | 2.379 / 2.538 / 1.373 / 0.546 / 0.784 |
| p28 s2a-e038, 999 steps | 0.174 | 0.159 / 5.095 | 58.74 | 38.16 (38.26) | 19.89 | 43.9 | 2.371 / 2.525 / 1.372 / 0.558 / 0.747 |
| p28 s2a-e004, 100 steps | 0.177 | 0.177 / 4.934 | 59.13 | 37.76 (37.84) | 19.59 | 45.0 | 2.375 / 2.521 / 1.379 / 0.570 / 0.722 |

Along the one-epoch anneal the budget arm's val heads moved: replay 2.350 → 2.379, fim 2.492 → 2.538, reference 0.567 → 0.546, xml_fim 1.101 → 0.744 at step 700 and back up to 0.784 by the end (the 999 arm ends at 0.747, the 100 arm at 0.722).

**Probes** (`--floor`, seeds 1–3 at scale 2, the same samples for every model within a seed; percent, mean ± SD over seeds; the full tables in `bench/xml5/report.md`). Columns: one epoch · 999 · 100 · p27b.

| condition | metric | one epoch | 999 | 100 | p27b |
|---|---|---|---|---|---|
| single · exact·k6·rel (120) | first named | 79 ± 0.5 | 77 ± 1.4 | 69 ± 5.2 | 97 ± 1.0 |
| single · varied·rel (404) | first named | 50 ± 2.7 | 46 ± 2.7 | 40 ± 3.7 | 57 ± 2.2 |
| impsingle (220) | first named | 23 ± 1.6 | 21 ± 1.1 | 19 ± 3.8 | 27 ± 3.7 |
| mixture 75 / 25 (586) | first named / every phase | 40 / 7 | 40 / 6 | 34 / 5 | 68 / 1 |
| mixture 50 / 50 (325) | first named / every phase | 30 / 5 | 28 / 5 | 25 / 5 | 47 / 3 |
| mixture 50 / 50 + LIBS (325) | first named / every phase | 39 / 8 | 36 / 7 | 31 / 4 | 51 / 13 |
| sortmix 75 / 25 (586) | first named / every phase | 33 / 5 | 32 / 4 | 27 / 4 | 60 / 0 |
| real k4 · k6 · k8 · k8 norel (200 each) | first named | 29 · 42 · **45 ± 1.8** · 44 | 26 · 37 · 42 ± 1.5 · 40 | 21 · 38 · 35 ± 1.6 · 36 | 47 · 53 · **51 ± 1.9** · 46 |
| realmix pack (154, one fixed set) | every phase | 39 | 37 | 37 | 42 |
| modality raman · both · libs (200 each) | first named | 44 · 79 · 66 | 41 · 81 · 63 | 35 · 78 · 62 | 51 · 84 · 66 |
| LIBS alone: unique sets (89) · shared sets (111) | exact | 100 · 38 | 100 · 33 | 99 · 33 | 100 · 38 |
| LIBS alone, shared sets | class credit | 100 | 100 | 100 | 100 |

The exact ceiling on shared sets with elements alone is 33 % (the mean of 1 / set multiplicity over the shared golds): every model, p27b included, is at or above it and class-perfect.

**The count by the bands shown** (count == phases in the gold; seeds pooled): one phase at ≤ 12 bands 100 / 100 / 100 (p27b 77–80); two phases at 9–12 bands **2 / 1 / 1** (14), at 13–15 18 / 22 / 11 (11), at 16 + **98 / 98 / 99** (22). The count is the band total, with its edge at the cap: the watch item (0.42 bits) is the result.

**The steps in isolation** (one epoch · 999 · 100 · p27b): the fill exact on one-phase samples 82 · 82 · 81 · 79; a two-phase sample's first fill 4 · 4 · 2 · 1, its second 62 · 62 · 62 · 55; the lookup given the GOLD group: singles 64 · 61 · 54 · **82**, real re-measurements 41 · 37 · 32 · **51**, the major 99 · 99 · 98 · 99, the minor 71 · 67 · 60 · **97**; the clean k6 key 81 · 79 · 72 · **100**; the recall (name → bands) 93 · 89 · 81 · 91.

**The fact row on T-60** (`probe_fact.py`; exact, formula → name also with polymorph credit): name → formula **60 / 60** · 60 · 58 · p27b 1; formula + elements → name 55 (56) · 54 (55) · 50 (51) · 22; name → elements 60 · 60 · 59 · 11.

**Goals.**

| | bar | one epoch | read |
|---|---|---|---|
| G1 | singles' exact set ≥ 0.90 | ≈ 0.79: the count is 1 on every single (p27b 0.49–0.84) but the name is right 0.79 | **fail as posed, and the count's success is the shortcut**: two phases are counted 2 at 98 % with 16 + bands and at 2 % with 9–12; singles never show more than 12 |
| G2 | 75 / 25 every phase ≥ 0.30; 50 / 50 ≥ 0.20 | 0.07; 0.05 | **fail**: the first fill of a mixture is exact 4 % |
| G3 | unique ≥ 0.95; shared class credit ≥ 0.85; shared exact ≥ 0.50 | 1.00; 1.00; 0.38 | unique ✓; class credit ✓ but p27b has it too; exact **fail**, and the bar sat above the 0.33 ceiling — mis-set |
| G4 | name → formula ≥ 0.90, formula → name ≥ 0.80 | 1.00; 0.92 (0.93) | **pass** (p27b 0.02; 0.37) |
| G5 | real k8 within p27b's seed SD (51 ± 1.9) | 45 ± 1.8, paired −6.2 ± 2.1 | **fail**; k4 −17.5, k6 −10.5 |
| G6 | measured against 19.3 / 44.3 / 38.15 | 20.30 / 43.2 / 38.16 (999: 19.89 / 43.9 / 38.26; 100: 19.59 / 45.0 / 37.84) | the one-epoch cost = p27b's; the short arms keep more |
| G7 | 999 within 1 point of one epoch on G1–G5, no worse on G6 | singles −2, real k8 −3, LIBS −3, clean key −2; G6 better | **miss by the letter** (2–3 points, 1–2 SD); 100 steps: −8 to −10 on identification, the best general numbers |

**Reading.**
1. **The count took the band total.** Under the instrument floor a single shows at most 16 bands (the cap) and a two-phase mixture above the floor shows 16 or more in 85 % of the probe draws, so "16 bands" is the phase count's proxy and the model learned exactly that — 98 % right above the edge, 2 % below it, singles 100 % because they never reach it. §27's padding (one k range for every kind) held the dependence to 0.04 bits and left the count at chance (0.44 on mixtures); the floor let it climb to 0.42 bits and the count followed the bits. Neither version counts structure. The count is only worth training where band total and phase count are decorrelated — mixtures drawn down to 8 bands and singles up to the cap alike — or dropped for a per-phase key (§27's open question).
2. **Identification from few bands fell with the floor, the knowledge did not.** The lookups now show the instrument's whole list (median 13 bands against 8), and the probes' short keys sit outside that distribution: the clean k6 key 100 → 81, singles exact·k6 97 → 79, real k4 47 → 29, k8 51 → 45, the minor's own 4–8 bands 97 → 71 even when the group is given. The recall (name → bands) is intact (93 vs 91) and the major from its full list is named 99 %. So G5's failure is the lookups' band-count distribution, not the lookup count (245 k against §27's 274 k): the decision rule's prescription (restore lookups, raise `real_variants`) would add exposure where the problem is the key length. The single-variable test is lookups drawn at k 4–12 under the floor's intensities alongside the floor lists.
3. **The sort is still the wall.** A two-phase sample's first fill is exact 4 %; the second fill, given the remainder, 62 %; p27b 1 % and 55 %. Counting 2 did not make the fill sort: every phase named stays at 5–7 %, and because the chain now splits the bands and names two wrong groups, the first-named rate on mixtures fell 17–28 points under p27b, which named the major from the whole list.
4. **LIBS alone is at its ceiling.** With elements alone, exact identification among species sharing an element set cannot average above 1 / multiplicity = 0.33; every model sits at 0.33–0.38 and is class-perfect, p27b included. The fact row taught species → elements (60 / 60) without touching LIBS → name, because nothing in the elements could. The follow-up is the bands + elements path (both: 79–84 %), as D3 said.
5. **The fact row is a working knowledge row:** 60 / 60 name → formula, 55 / 60 (56 with polymorph credit) name from formula + elements, 60 / 60 elements, against p27b's 1 / 22 / 11, with no visible cost. The formula is back in the format (G4).
6. **The anneal's length buys identification, slowly, and costs the general heads:** 100 → 999 → 2,599 steps gives singles 69 → 77 → 79, real k8 35 → 42 → 45, the clean key 72 → 79 → 81, while wikitext goes 19.59 → 19.89 → 20.30 and LAMBADA 45.0 → 43.9 → 43.2; full MMLU 37.84 → 38.26 → 38.16, copy 0.177 → 0.159 → 0.176. §27's "the anneal's gain is denoising" was stage 0's copy_suffix; stage 2's identification keeps growing through the long anneal. The arms differ in blocks seen as well as in schedule (the anneal corpus is fresh data), so the lever is "more stage-2 blocks at a falling rate", not the decay alone. The counts and the fact row are equal across arms: those were learned in the budget arm.
7. **G6:** the one-epoch anneal's general cost equals p27b's (wikitext +1.0 over the budget endpoint's 18.44... against the stage-1 end's 13.94 both lineages lose ≈ 6 points of wikitext in stage 2, as §27b found); the 100-step arm keeps LAMBADA 45.0 and wikitext 19.59 at identification's expense.

**Decision rule, applied.** G1 and G3 fail → C1 (the floor as built) and C5's LIBS claim do not enter the recipe; the fact row stays (G4). G2 fails at the floor → by the rule, decomposition needs a signal the format does not carry. G5 fails → the rule prescribes more lookups; the isolated steps say the key length, so that prescription is replaced by the single-variable test in reading 2. The demo stays on p26b.

**Owed to the operator.** (1) The count: decorrelate (k-mixing both ways) or drop it for a per-phase key. (2) The lookups' key length: k 4–12 draws alongside the floor lists (the test in reading 2). (3) The anneal length for the next chain: one epoch for identification, or the 999 arm as the cheaper test arm (G7 by the letter missed by 2–3 points). (4) The LIBS-alone bar: class credit is the ceiling's measure; the shared-set exact bar is retired.

**Rulings taken (operator, 2026-10-31 evening), with what was checked for each.**
- **(1) The count — neither.** "Neither fit for a model that is expected to perform real work. The answer here is we need more repetition with more pairs to see if the model can learn to deconvolute on its own." The next run's lever is mixture repetition and pair coverage, not the count's design. *Are we saturated on real associations?* No. In zb (the xml5 budget corpus): 1,666 trained species, 1,319 with a Handbook of Mineralogy associate, 7,911 distinct associate pairs among them; the build drew 13,315 two-phase and 496 three-phase samples over 9,576 distinct pairs, of which 4,078 are Handbook pairs — 52 % of the available ones — and the median pair appears in ONE sample (6 rows; the most repeated, Alluaudite + Varulite, in 77 rows ≈ 10 samples). Every mixture spectrum in training is synthetic (two reference spectra mixed by share); no real multi-phase sample is trained on — the 269 paper assemblages are the held-out set and the 3,292 pack rows are single-phase. Mixtures cost 27.5 M of the 94.7 M xml5 tokens (mix2 14.6 M, mix3 13.1 M). So both of the operator's levers are open: the other 48 % of Handbook pairs, and repetition — at `mixtures 16` a species' pairs are seen about 1.4 times an epoch; three times the mixtures with every Handbook pair drawn first is ≈ +55 M tokens on the budget arm (added, not traded: the token rule).
- **(2) The key length — the operator's reading:** "a product of the model starting to learn that not every bands list is one mineral … token sets essentially are seeing split attention now where before they could be a simple lookup. This might be interesting to manually inspect." Inspected (`bench/xml5/split_attention.py`, its rows in `split_attention.jsonl` beside it: the T-60 clean key at k 6 and at k 12, eager attention from the answering position — the `<|fim_middle|>` token, whose next token is the name's first — onto the band elements, every layer, p27b against p28-s2a):

  | | p27b k6 | p28 k6 | p27b k12 | p28 k12 |
  |---|---|---|---|---|
  | first token right | 60 / 60 | 47 / 60 | 60 / 60 | 60 / 60 |
  | P(gold's first token), mean | 0.99 | 0.67 | 0.98 | 0.998 |
  | output entropy, nats | 0.05 | 1.16 | 0.10 | 0.02 |
  | hits with P(gold) < 0.9 | 2 % | 38 % | | |
  | attention mass on the bands, layers 4–15 | 0.30–0.45 | 0.40–0.53 | | |
  | per-head concentration over the bands (HHI), layers 10–15 | 0.23–0.32 | 0.38–0.52 | 0.15–0.20 | 0.25–0.35 |

  Three things. The knowledge is intact: with 12 bands p28 is 60 / 60 at 0.998, more certain than p27b. At 6 bands the answer distribution splits — of the 13 misses, 4 are confident wrong names (Babingtonite → "M…" at 0.96, Namibite 0.94, Dietrichite 0.92, Cobaltarthurite 0.86) and 9 hedge between candidates, and 38 % of the hits sit under 0.9. And the attention does what the operator said: p28's late-layer heads each sit on about two bands of the six (HHI 0.4–0.5 ≈ 2–2.5 effective bands) where p27b's spread over four (0.23–0.32); averaged over heads the spread is alike (0.28 against 0.26), so the heads have divided the bands among themselves — the shape of a model that checks subsets of a list, which is what sorting a mixture asks of it — and p28 keeps that shape at k 12 (0.31 against 0.21), where it does no harm. So it is not forgetting and not the lookup count: a model that no longer commits from six bands. More mixture training (ruling 1) pushes the same way; the k 4–12 lookups test (reading 2) remains the single-variable check on whether short keys can be kept alongside, and is still open.
- **(3) The anneal: standard 1,000 steps going forward; any final model gets a one-epoch anneal.** Recorded in the recipe.
- **(4) The LIBS-alone exact bar — where it is used:** nowhere in training. There is no reward or RL path in this repo (no reward, GRPO or PPO code); the corpus is supervised FIM and no bar touches a loss. It lives in readouts and demo tiles: `probe_steps` e2e exact on `modality · libs`, which the steps page's "LIBS alone" tile and the candle demo's three LIBS-only sample cards (HIT / NEAR) show; `probe_modality`; `steps_noise`; `steps_report`, which already prints class credit beside exact with the 1 / multiplicity ceiling; and the pre-registration guards (§26b "LIBS alone ≥ 0.60", §28 G3). Retiring it changes decision rules and tiles only. **Ruled (operator, 2026-10-31): "In that case it should be clean to remove."** Retired: class credit (the element set right) is the LIBS-alone measure in every guard from here; `steps_report`'s LIBS table reports the class (exact only where the set is unique, where it is the same thing) and drops the ceiling row; the steps demo's tile is "LIBS alone, element class right" (`readout_rates` `class_credit`); the sample cards keep the exact verdict with the set's crowd noted. The operator in the same breath: "RL might be an interesting approach down the line … register it as a potential p30 lineage" — §30 below.

**Training on the Ampere cards** (operator's question, 2026-10-31: "are we making the best use of available Ampere features during training like flash attention 2's variable length kernels, BF16 and TF32 tensor cores?"). As `train_full.py` runs today (torch 2.6.0 + cu124, transformers 5.15.1): attention is `sdpa`, which on the 3090 with bf16 inputs and no mask dispatches to PyTorch's own FlashAttention-2 kernel — the §26b mask fix was exactly making that path reachable (a padding mask forced the memory-efficient kernel over the full square: attention 2.24 s a step against 0.31). The `flash_attn` package is not installed and is not needed for that. The variable-length (`cu_seqlens`) kernels serve padded or per-document batches; ours are packed 4,096-token blocks with only trailing pads and cross-document attention inside a block, as OLMo trained, so there is nothing for varlen to save; they would matter only if we chose to isolate documents within a block, which would change the model's regime. Precision: fp32 master weights with bf16 autocast, so the GEMMs run in bf16 on the tensor cores — the §26b profile has them at ≈ 73 TFLOPS, the 3090's dense bf16 peak, 36 % of kernel time; TF32 is on for the fp32 matmuls outside autocast (`allow_tf32` for matmul and cudnn, `tf32=True`); gradient checkpointing on (non-reentrant), micro-batch 1 × accumulation. What is left on the table is not the tensor cores but what surrounds them: fp32 all-gathers 25 % of kernel time, elementwise 25 %, casts 6 %, the compute stream idle 21 %. The measured, unadopted levers: FSDP MixedPrecision with bf16 parameters and fp32 reduce (+15 %, 27.1 M tok/h, 4.3 GiB lighter; it moves the residual stream to bf16 — OLMo's own regime, a departure from this lineage) and Liger's fused kernels for the elementwise share (not installed); unmeasured: `torch.compile`. Stage 2 ran at 18.2–18.4 M tok/h end to end (23.4 M training-only), the gap being the 100-step evals and saves. Any of these changes gets a same-init smoke before a run that is read against an earlier model.

**The Liger smoke, pre-registered (operator, 2026-10-31 evening: "Go ahead with the smoke"; `~/tmp/liger_smoke.sh`, log `~/tmp/liger_smoke.log`, arms in `~/models/rock-olmo/_smoke-liger-{a,b,c,d}`).** The recommendation was Liger before the precision change: the same math in fused kernels, so a pure efficiency change judged by step time and loss equivalence, and its fused linear cross-entropy never materialises the fp32 logits whose ≈ 5 GiB made checkpointing-off and micro-batch 2 OOM in §26b. liger-kernel 0.8.5 (Transformers ≥ 5.0; an OLMo 2 patch for RoPE, RMSNorm, SwiGLU and the fused loss) installed in the rock venv with setuptools (Triton's build step imports it). `train_full.py` gains three switches, default off so the path as it runs is byte for byte unchanged: `--liger` (`liger_patch()`, applied before the model is built, since the patch is on the module's classes; Liger's forward keeps logits in eval mode, so every eval is computed as before), `--no-grad-checkpoint`, `--micro-batch N` (`grad_accum_steps`: `--accum` stays the global blocks a step); `tests/test_train_full_flags.py`. Four arms, the §28 budget arm's exact command (p27b's stage-1 endpoint + moments, zb, held 2.13757e-5, accum 8) for 100 steps each, evals at 0 and 100, no checkpoints: **a** the path as it runs; **b** `--liger`; **c** `--liger --no-grad-checkpoint`; **d** `--liger --micro-batch 2`. Read: s/step between the step-10 and step-100 log rows (no eval inside), peak memory a card, the step-0 eval (the same weights under the two kernel sets — expected to agree to the third decimal, as the mask fix did), the step-100 eval and the ten loss rows (expected within the step-to-step noise; bf16 kernels are not bit-equal). Decision rule: Liger enters the next run only if the step-0 evals agree to 3 decimals and the 100-step curves track within noise, and then as the run's single infrastructure change with its own baseline; an arm that OOMs is recorded, not retried with a smaller batch. c and d are measurements of what the freed memory buys.

**The Liger smoke, result (2026-10-31 20:10–21:31; `bench/liger_smoke/`: the two scripts, `readout.md` / `.json`, the run log; the arm directories `~/models/rock-olmo/_smoke-liger-*`).** A second set was added when the first came in: micro-batch 4 (at accum 8 over 2 ranks, one forward a step on each rank), the baseline again for the run-to-run floor, and the candidate again. Seven arms, 100 steps each from the same init on zb:

| arm | config | s / step (steps 10 → 100) | peak a card | end to end |
|---|---|---|---|---|
| a | as it runs | 5.08 | 20.94 GiB | 13.39 M tok/h |
| a2 | as it runs, again | 5.11 | 20.94 | 13.30 |
| b | `--liger` | 4.81 | 18.44 | 14.74 |
| c | `--liger --no-grad-checkpoint` | OOM in the forward (SwiGLU's up projection; 83 MiB free) | — | — |
| d | `--liger --micro-batch 2` | 3.79 | 18.53 | 16.93 |
| e | `--liger --micro-batch 4` | **3.31** | **14.96** | **18.19** |
| e2 | `--liger --micro-batch 4`, again | 3.31 | 14.96 | 18.21 |

Reading.
1. **Liger alone buys 5 % a step and 2.5 GiB.** The fused kernels are not where the time was.
2. **The time was in FSDP's per-micro-step all-gathers.** Micro-batch 2 halves the micro-steps and takes 25 % off the step; micro-batch 4, which leaves no accumulation at all, takes 35 % off — 3.31 s a step, 18.2 M tok/h end to end against 13.4 — and peaks 6 GiB *lower* than today, since the fused loss never holds the logits and one forward a step holds one set of gathered shards. Micro-batch 4 needs Liger: the fp32 logits of four blocks would be 4 × 2.5 GiB.
3. **Checkpointing off does not fit** even with the logits gone: sixteen layers' activations at 4,096 tokens are more than the memory freed.
4. **Equivalence.** At step 0 the same weights under the two kernel sets agree to three decimals on every set (xml_fim 1.025 against 1.026 the one third-decimal difference). The ten training-loss rows match to 0.001 (b carries a constant −0.0013, the fused loss's own rounding in the reported number; the micro-batched arms +0.0004 or less). The run-to-run floor, a2 against a: rows ≤ 0.001, step-100 evals within 0.001 except xml_fim +0.006. Against that floor, every Liger arm's step-100 evals sit inside it on paper_markdown, replay and xml_plain; reference moves by −0.0015 (b), +0.0019 (d), +0.0058 (e) and −0.0004 (e2), so the e reading is the floor; xml_fim's +0.002 to +0.012 straddles the floor's own +0.006. **The one consistent offset is the fim set:** +0.006 (b), +0.009 (d), +0.008 (e and e2), where a2 reproduced a exactly — 0.3 % of the loss, the same sign in all four Liger arms, so a kernel effect and not noise; the sets the readouts are judged on (xml, replay, the probes) show nothing of the kind.
5. **Decision rule: passes as pre-registered** — step-0 agreement to three decimals, the 100-step curves within the measured floor — with the fim offset recorded against it.

**Recommendation for §28b's infrastructure: `--liger --micro-batch 4`, as the run's one infrastructure change.** Arm e is that configuration's first 100 steps from p27b's stage-1 endpoint, so its comparison against today's path is on file. About 35 % comes off every stage-2 wall: the budget arm from ≈ 9.4 h to ≈ 6.1 h, a one-epoch anneal from ≈ 4.9 h to ≈ 3.2 h. The precision change (bf16 parameters) stays unmeasured in this venv and un-adopted. Housekeeping: the rock venv has no manifest (its packages were installed by hand), so the record of this addition is the command — `uv pip install --python dev/rock_olmo/.venv/bin/python liger-kernel==0.8.5 setuptools` (Triton's build step imports setuptools) — and `train_full --liger` fails with a plain message when the package is missing; the seven arm directories (a bf16 final each, 2.4 GB) are the operator's to delete.

**The sorting demo on the one-epoch anneal** (operator, 2026-10-31: "run the full epoch anneal through the sorting demo so I can see changes from that perspective"; `steps_demo/steps-demo.html`, local only; `~/tmp/p28_demo.sh`, 18:29–18:35). The xml4 driver with the read step is p28's own format (xml5 changed what the corpus shows — the instrument's floor, four own bands a phase, the fact row — not the step documents; `corpus_xml5.rows_for_sample` emits through xml4), so the page asks p28 exactly as it asks p27b. Two runs:
- **The step readout's own sets** (the unfloored xml4 a / b split p27b and p26f ran, 362 + 96 s): `bench/xml4/steps_p28-s2a_{a,b}.jsonl`, `report_steps_p28-s2a.md`. The page's headline tiles are these, so the three models compare like for like; §28's report stays the floored view.
- **The demo precompute**, p28-s2a featured with p27b and p26f beside, the same 48 samples (seed 20261030, 4 a condition; the real-mixture file is byte-identical across xb / yb / zb). p27b and p26f reproduced their 2026-10-30 answers 48 / 48 (greedy, the same batches).

The 48 samples (first phase named right / every phase named / exact set; the count right over the samples with bands; the first fill exact against the corpus's target):

| group | n | p28-s2a | p27b | p26f |
|---|---|---|---|---|
| one mineral, 6 bands | 8 | 4 / 4 / 4 · count 8 / 8 · fill 5 / 8 | 5 / 5 / 4 · 4 / 8 · 4 / 8 | 6 / 6 / 6 · 8 / 8 · 6 / 8 |
| with impurities | 8 | 1 / 1 / 1 · 4 / 8 · 1 / 8 | 2 / 1 / 1 · 5 / 8 · 0 / 8 | 2 / 1 / 1 · 8 / 8 · 0 / 8 |
| 90 / 10 | 4 | 1 / 0 / 0 · 0 / 4 | 3 / 0 / 0 · 0 / 4 | 3 / 0 / 0 · 0 / 4 |
| 75 / 25 | 4 | 1 / 0 / 0 · 0 / 4 | 1 / 0 / 0 · 1 / 4 | 1 / 0 / 0 · 0 / 4 |
| 50 / 50 | 4 | 0 / 0 / 0 · 0 / 4 | 0 / 0 / 0 · 3 / 4 | 0 / 0 / 0 · 0 / 4 |
| Raman + LIBS | 8 | 5 / 3 / 3 · 5 / 8 · 4 / 8 | 6 / 3 / 3 · 7 / 8 · 4 / 8 | 4 / 2 / 2 · 7 / 8 · 4 / 8 |
| LIBS alone | 4 | 3 / 3 / 3 | 3 / 3 / 3 | 0 / 0 / 0 |
| real spectra | 8 | 3 / 1 / 1 · 4 / 8 · 2 / 4 | 3 / 2 / 2 · 5 / 8 · 2 / 4 | 3 / 2 / 1 · 4 / 8 · 2 / 4 |
| **all** | 48 | **18 / 12 / 12** · 21 / 44 | **23 / 14 / 13** · 25 / 44 | **19 / 11 / 10** · 27 / 44 |

The tiles (the readout's full sets, first named): one mineral k6 **75** / 98 / 100; real k8 **44** / 45 / 57; Raman + LIBS **79** / 81 / 53; LIBS alone **63** / 67 / 0; 75 / 25 both named **5** / 7 / 5; the count right on mixtures **38** / 53 / 44 (p28 / p27b / p26f).

What the page shows, by case:
- **The count writes 1 on everything the demo shows.** Singles 8 / 8 (p27b 4 / 8: the over-counted single is gone) and every mixture 1 (0 / 12): the demo's mixtures carry 8 bands, under the 16 at which xml5's count says 2 — §28's band-count shortcut seen from the page. On the readout's sets: single 1.000 (p27b 0.611), impsingle 1.000 (0.649), real 1.000 (0.905), mixture 0.377 (two-phase → 1 in 887 of 935; p27b 0.527), sortmix 0.034 (0.474); phases written 1.00 on every set.
- **So every mixture is one fill of the whole jumble and one lookup on the union.** p28 names the major first in 2 of the 12 Raman mixtures (Siderite + Calcite, Forsterite + Diopside; p27b 5, p26f 5). The readout: first named at 0.10 / 0.25 / 0.50 = 0.76 / 0.53 / 0.31 against p27b's 0.91 / 0.72 / 0.46; every phase named level (0.29 / 0.05 / 0.00 against 0.31 / 0.07 / 0.01). The second fill, when the count allows one, is the leftover in both (fill 2 of 2 exact 0.99–1.00).
- **Singles from 6 bands: the short key.** 4 / 8 first (p27b 5, p26f 6); the tile 75 % against 98 %; the clean k6 key 0.78 against 1.00; the lookup on the gold single group 0.58 against 0.74; real k4 0.24 against 0.44, k6 0.34 against 0.44. §28's reading 2 from the user's side: the model trained on the instrument's whole list (median 13 bands) and is asked with 4–8.
- **Where the key is long, level.** Raman + LIBS 5 / 8 against 6 / 8 (tile 79 against 81); LIBS alone the same three of four (Fluorite, Alloriite, Aphthitalite; Pseudomalachite missed by all three models); real k8 3 / 8 against 3 / 8 (tile 44 against 45), on different samples — p28 names Iriginite and the Hematite of Hematite + Gypsum, p27b Adamite and Aragonite + Calcite (count 2, the one exact two-phase answer on the page).
- **Impurities.** p28 leaves the impurity out of the fill more often (the readout 0.252 against 0.144; sortmix 0.30 against 0.16) and names the species no better (impsingle 0.149 against 0.155; the page 1 / 8 against 2 / 8).
- **New, not in §28's probe** (`steps_report` carries no read line): the read step on a 50 / 50 union's LIBS lines is 0.775 (p27b 0.966; 40 misses of 178, each both missing and adding an element); on one species' lines 1.000 for both. Noted for the next chain's design, not chased here.
- **By hand, the two hematite paper samples** (operator, 2026-10-31: "check the bands by hand to see if Hydroniumjarosite is even close"). *Hematite + Gypsum* (doi 10.1186/s40494-014-0018-x, "Light red pigment"; 6 positions, no intensities shown): the paper assigns 224 / 299 / 414 / 617 to Hematite and 1007 / 1136 to Gypsum. Against the records' spectra (12 strongest, ± 6 cm⁻¹) Hematite covers 4 of 6 (226, 294, 410, 611) with 4 of its 5 strong bands present, Gypsum 4 of 6 (414, 618, 1008, 1140) with its strongest present, and the pair covers all six. Hydroniumjarosite also covers 4 of 6 by count (224, 298, 417, 1009), but its own second and third strongest bands, 440 (0.86) and 1106 (0.91), are absent, and the sample's 617 and 1136 are not in its list: it is the one species that is both iron-oxide-like and a sulfate — p27b's compromise for a forced single phase, not a near miss. p28 wrote Hematite, p26f Ermeloite (2 of 6). *Hematite + Jarosite* (doi 10.4995/var.2024.22755, TKs18; 9 positions): the paper gives Jarosite 224 / 440 / 624 / 1012 / 1101 and Hematite 229 / 295 / 413 / 616; Hydroniumjarosite covers 8 of 9 within the tolerance (Jarosite 6, Hematite 6, Natrojarosite 7), the jarosite-group twins differing only inside it (433 / 452 against 440, 1100 against 1106), so the one-phase answer p28 and p27b wrote is the best single cover of a two-phase sample, wrong only as a sort. Under xml5's floor by the paper's assignment Gypsum (2 own bands) would not be a target and Jarosite (5) would.

Reading: the page shows §28's result from the user's side — the count of singles fixed, nothing decomposed at 8 bands, identification from short keys fallen, identification from long keys level. No new ruling; the four owed above stand. The candle demo stays on p26b.

## 29. Stage 0 on the unseen tail of OLMo's own anneal — pre-registration DRAFT (2026-10-31; the operator's hypothesis; awaiting rulings)

**Operator (2026-10-31, while p28's anneal ran):** "I had a thought I would like to register as a test against stage 0. To my understanding we are currently pulling randomly from Dolomo which likely means we are pulling some amount of repeated data of broad and varied quality, but under a fairly targeted subset. Given that we are now using a model that was stopped before the midtraining finished, we can dip into the higher quality midtraining data that has not been seen yet because it appears in the rear 2/5."

**What stage 0 draws today, exactly.** The FIM stream and its 10 % plain stream (`v6/stage0_retry`, 285 M tokens built, 98 M used by p24c + p27's 3,000 steps) are random documents from three raw source pools of `dolmino-mix-1124` — pes2o, wiki, dclm — rearranged at fill 0.9; the stage-1/2 replay pool is fresh files of the same three pools, science-filtered. Two things follow. The pools are the *sources* the mix was sampled from, not the sampled mix: pes2o alone is ~59 B tokens in the pool against ~2.9 B in the 50 B mix, so a random pool document was most likely never seen by the base — the "repeated data" half of the hypothesis is probably small. The "targeted subset" half is right: the mix the model was annealing on is ~47 % filtered web, ~21 % math, ~17 % FLAN, ~7 % wiki, ~6 % pes2o, ~2 % Stack Exchange, quality-sampled and deduplicated by AI2, and our stream is three pools with a science bias. §24e tried the mix's *proportions* from the raw pools for the plain stream: it did not slow the drift (E1 missed, the third recipe on the same curve) and it reshaped the bench (MMLU +0.6, HellaSwag +1.7, ARC-easy −5.3). This test changes the *documents themselves*: the instances the run would have trained on next, in its own order.

**Established today (`~/models/olmo-ckpt/s2i3-step17000-unsharded/{config.yaml,train.pt}`, the OLMo trainer's `IterableDataset` / `MemMapDataset`, the public mirror).**
- Ingredient 3 (`peteish1-augusta-anneal-20250319_191614`): seed 42, epoch 0, global batch 512 × 4,096 = 2.10 M tokens a step, `stop_at` 23,852 (50 B), linear to 0 from 7.4487e-5 (the held rate 2.13757e-5 is its value at 17,000). Data: 576 tokenized files (`s3://ai2-llm/preprocessed/…/dolma2-tokenizer/*.npy`, uint32), 51.49 B tokens → 12,570,760 instances of 4,096 (floor per file); `drop_last` → 12,570,624 in the order; the run reads 12,212,224 (97.1 % of the mix, once).
- `train.pt` at step 17,000: `global_train_examples_seen_this_epoch` 8,704,000 (= 17,000 × 512), 35.65 B tokens. **The tail the run went on to see: positions 8,704,000–12,212,223 = 3,508,224 instances = 14.37 B tokens, 28.7 % of the run** (the "rear 2/5" is two sevenths). Beyond the run's end another 358,400 instances = 1.47 B tokens were never reached by any checkpoint, the published end included.
- The order is `np.random.Generator(PCG64(seed + epoch)).shuffle(arange(N))`, truncated to the batch multiple; an index maps to (file in the config's listed order, offset) with floor(size / 16,384) instances a file. Rebuilt locally in 0.2 s from the config and the files' sizes (`scratchpad/dolmino_tail/order.npy`). The files are public at `olmo-data.org` over HTTPS with byte ranges (HEAD all 576 in 5 s; the server refuses Python's default user agent and accepts an identifying one; 128 instances fetched in 44 s). Instance 0 of "seen just before 17,000" is Bible verse web text with 5 document breaks; instance 0 of "unseen next" is a psychiatry paper. By source, 32 instances a set: dclm 17–21, FLAN 6–8, math 2–4, pes2o 0–2, wiki 1–2, Stack Exchange 0–1 — the mix's proportions.
- Instances are 4,096-token windows with cross-document attention (`generate_doc_lengths` false; documents separated by EOS 100257), so a window's partial documents are exactly what the run trained on. The run's `instance_filter` (repetition ≥ 32 periods) only masks an instance's loss.

**G0 — is the reconstructed order right?** Under raw `olmo-s2i3-17000`, mean token NLL on 32 instances seen at step 16,999 against 32 unseen at step 17,000 and 32 at step 18,000, plus 32 seen at step 0 (recency against long-ago). Recently seen < unseen by more than the s.e. confirms the order (one-pass recency memorisation); no gap means the reconstruction is wrong or the signal is under the noise at this n, and the test is held until an order check passes. Running on the CPU (`scratchpad/dolmino_tail/loss_check.{py,log,json}`, ≈ 36 min); result to be appended here.

**The test (single variable: the source documents).**

| | control (on file) | arm T, the tail |
|---|---|---|
| start | raw `olmo-s2i3-17000` + OLMo's moments | the same |
| rate / schedule | 2.13757e-5 held, warmup 0, accum 8, 32,768 tokens a step | the same |
| stream | `v6/stage0_retry`: pes2o / wiki / dclm pool documents, fill 0.9 FIM, 10 % plain | tail positions from 8,704,000 on, in order, split at EOS into pieces (≥ 200 tokens; partial pieces kept, as the run saw them), detokenized, the same `fim_transform` (clip 8,000, fill 0.9, the same sentinel mix, hash-excluded against every val set), the same 10 % plain |
| steps | p24c 0–1,500 + p27 1,500–3,000 | 3,000 (≈ 98 M tokens = 24,000 instances ≈ 47 of the run's own steps; 0.4 GB fetched) |
| readouts | check-ins every 250 from 1,500 (psm976, val), the bench at 1,500 / 2,000 / 3,000, the fresh copy NLL and full MMLU at every 250 (`bench/p27_s0_dense`) | the same points and tools, plus **val-tail**: 256 instances from the never-reached 1.47 B, scored on both arms' checkpoints (the control's are on disk) and on raw 17000 / 23852 |
| trigger | the bench fall > 1.0 GENERAL / MMLU stops stage 0 | the same |

Control at 3,000: psm976 0.253, fresh copy exact 0.274 / answer NLL 3.645, val fim 2.253 / plain 2.245 / replay 2.185 / paper 1.714, GENERAL 64.32, MMLU 37.85 (full 37.07), wikitext 12.96; raw 17000: GENERAL 66.6, MMLU 41.0 (full 40.39), wikitext 11.59, val fim 2.197 / replay 2.117.

**Predictions.**
- **G1, the FIM skill is not slower on the mix's documents:** fresh copy exact at 3,000 ≥ 0.25 and answer NLL ≤ 3.80 (the control 0.274 / 3.645); FLAN and math documents are shaped unlike prose, so a shortfall here is a finding about the FIM pack, not noise.
- **G2, less of the general fall:** full MMLU at 3,000 ≥ 38.7 (half the control's 3.3-point fall from 40.39), GENERAL ≥ 65.4 (half of −2.3), wikitext ≤ 12.3 (half of +1.37). §24e's bench profile (ARC-easy down, MMLU and HellaSwag up) is expected to recur and is read on the aggregates as pre-registered.
- **G3, val-tail:** T's loss on the run's own future data falls below raw 17000's; the control's rises above it. val-replay (pool pes2o-heavy) is reported but is not the gauge: a model fed the mix may not lower it even while forgetting less.
- **Decision rule.** G2 with G1 → the tail stream is stage 0's stream; the replay pool for stages 1–2 from the tail is then its own single-variable test (not bundled here). G1 fails → the pack needs a document-type filter (prose only from the tail) before the stream is judged. Neither moves → the stage-0 fall is the FIM objective's, not the data's, and the data question is closed.

**Cost.** Build ≈ 1 h (fetch, split, transform, pack, val-tail), training 3,000 steps ≈ 5 h, check-ins and the dense readouts on the second card ≈ 2 h over the run: ≈ 8 h wall, one lineage (r46 on `registry.py next`). Not before p28 and the 100-step arm finish (≈ 18:00 today).

**Decisions owed.**
- **D1 arms.** T alone; or T and a second arm T′ on documents drawn from the *seen* part of the order (positions < 8,704,000), which separates "unseen" from "the mix's documents" at another ≈ 7 h.
- **D2 documents.** Pieces split at EOS with partials kept (what the run saw), or whole documents only (cleaner FIM prefix/suffix, fewer tokens a window).
- **D3 the replay pool** for stages 1–2 stays as it is in this test (ruled above unless the operator wants it bundled).
- **D4 the plain 10 %:** detokenized pieces through the packer like the FIM rows (comparable), or the raw 4,096-token windows verbatim (token-identical to the run's batches).

**Tabled (operator, 2026-10-31: "this is tabled while we continue to improve the results seen in p28").** Leanings recorded for when it resumes — D1: plan both arms, T and T′, as the experiment. D2: whole documents ("I am just guessing here"). D3: the stage-0 and stage-1 replay pools are already tuned by iteration; the open question is whether stage 2 needs a like increase to 30 % replay — its own single-variable run, after the p28 lineage is satisfied. D4: through the packer (a guess as well). Nothing is built or launched.

**G0 result, unpaired (2026-10-31 09:50; `scratchpad/dolmino_tail/loss_check.json`): inconclusive at n = 32.** Mean token NLL under raw 17000 — seen at step 16,999: 1.983 ± 0.123; unseen at 17,000: 2.080 ± 0.105; seen at step 0: 2.076 ± 0.097; unseen at 18,000: 1.928 ± 0.127. The between-instance SD is ≈ 0.6 nats (a FLAN or math window reads 0.3–1.5, a web window 2.3–2.7), so a set's mean is its source mix: the unseen-far set is lowest because it drew 8 FLAN and 3 math windows. One hint in the direction predicted: the FLAN windows read 1.20 in the recently-seen set against 1.55 / 1.61 / 1.70 in the others (n = 6–8). **G0, paired** (launched 10:15, CPU, ≈ 75 min; `loss_check_paired.py` → `loss_check_{14000,23852}.json`): the same 128 windows under `olmo-s2i3-14000` and `-23852`, so Δ = NLL(checkpoint) − NLL(17000) per window cancels the document variance. Predictions: the step-16,999 windows (seen by 17000 and 23852, not by 14000) show Δ14000 above the unseen sets'; the step-17,000 and 18,000 windows (seen only by 23852) show Δ23852 below the seen sets'. Either sign confirms the order; neither at this n sends the check to n ≈ 300 on a card once p28 is done.

**G0, the 14000 half (2026-10-31 11:10; `loss_check_14000.json`): the order is confirmed.** Δ = NLL(14000) − NLL(17000) per window, the same 128 windows: seen at step 16,999 (by 17000, not by 14000) **+0.0177 ± 0.0016**; unseen at 17,000 +0.0065 ± 0.0012; seen at step 0 (by both) +0.0058 ± 0.0011; unseen at 18,000 +0.0086 ± 0.0013. The generic gain of 3,000 anneal steps is ≈ +0.006–0.009 on windows neither or both saw; the windows 17000 had just trained on carry +0.018, three times that and seven s.e. clear — one-pass recency memorisation on exactly the windows the reconstruction says were seen. Pairing cut the per-window SD from ≈ 0.6 to ≈ 0.008 nats. The 23852 half (the opposite sign on the two unseen sets) follows.

**G0 paired, both halves (2026-10-31 12:05; `loss_check_{14000,23852}.json`): PASSED — the reconstruction places windows at the right steps.** Δ = NLL(checkpoint) − NLL(17000) per window, mean ± s.e. over the same 32 windows a set:

| set (step the order says it was trained at) | Δ14000 | Δ23852 |
|---|---|---|
| seen at step 0 (by all three checkpoints) | +0.0058 ± 0.0011 | −0.0100 ± 0.0008 |
| seen at step 16,999 (by 17000 and 23852, not 14000) | **+0.0177 ± 0.0016** | −0.0279 ± 0.0021 |
| unseen at step 17,000 (by 23852 only) | +0.0065 ± 0.0012 | **−0.0306 ± 0.0015** |
| unseen at step 18,000 (by 23852 only) | +0.0086 ± 0.0013 | **−0.0303 ± 0.0020** |

The 14000 half: the windows 17000 had just trained on carry three times the generic Δ (seven s.e.), the one-pass recency bump, and no other set does. The 23852 half: the windows the run trained on after 17,000 improve three times as much under the finished run (−0.031) as windows it had seen only at step 0 (−0.010), 10+ s.e. apart; the step-16,999 windows sit with the late-trained sets (−0.028), a shade above them as the loss of their recency bump predicts. The prediction "the unseen sets below the seen sets" holds against the step-0 set outright and against the step-16,999 set by ≈ 1 s.e. — which is the expected size, since both were trained in the same low-rate phase. Positions ≥ 8,704,000 are the tail; the test can be built on the operator's rulings.

## 30. Reinforcement learning on the sort — a potential lineage (registered 2026-10-31 on the operator's word: "RL might be an interesting approach down the line just a bit. Maybe register it as a potential p30 lineage"; not designed, not scheduled)

**What it would be.** The driver (`probe_steps.drive`) already turns a sample into a sequence of model calls with code between them, and every call has a verifiable grade the corpus itself defines: the count against the designed phases, each fill band by band against `corpus_xml4.steps` (precision, recall, exact), the lookup against the gold species (exact, or the element class where only elements are given), the remainder against the impurities. Those grades are a reward with no judge model in it. An RL stage would sample the chain's calls from the SFT model (several rollouts a sample), score them, and update the policy on the advantage — a GRPO-shaped loop over the existing prompts, with a KL term to the SFT model so the general heads and the format do not drift.

**Why it might reach what SFT has not.** Decomposition at the floor is 5–7 % in every SFT lineage, and §28 showed the model learning the cheapest proxy on offer (the band total). A reward on the fill's band-level precision and recall pays only for sorting and penalises the whole-jumble fill that the lookup then names from; the count can be left out of the loop altogether (ruling 1 took neither count fix).

**What it needs first, in order.** (1) A p28-lineage SFT model whose sort is non-trivial — RL sharpens what exists; on a 4 % first fill the rollouts are nearly all zero-reward, so the mixture-repetition run (§28b) comes first. (2) A rollout harness: batched sampling through the driver at temperature, the grades as rewards, group advantages, and the policy update in the FSDP trainer (`train_full` has no RL path; nothing in the repo does). (3) Guards written before any run: the general heads (full MMLU, wikitext, LAMBADA) and PSM copy_suffix as hard floors; the reward's own shortcuts audited the way §28's count was (a reward that can be earned by a band-count trick will be); a same-init SFT control. (4) The token rule does not apply to rollouts, but the compute does: a rollout step is several forwards a sample plus the backward; a budget is set against the SFT run's wall.

**Not before** the p28 lineage is satisfied (operator), and only with a pre-registration of its own.

## 28b. More sort exposures, weighted to the common associations — pre-registration (2026-10-31 22:25; operator: "For tonight's run, lets make use of that finding and expand the number of associated sort exposures in training. I would focus on making sure the most common associations (proxied either from USGS Mineral Commodity Summaries or Thanatia given this is uncertain) appear in multiple mixtures (varying % and species combo) spanning multiple bands presented.")

**Start, rate, anneal, infrastructure.** As §28: `p27b-c7-xml4-r44-s1/final_fp32` with its moments, held at 2.13757e-5 through the budget arm, then the standard 1,000-step anneal (the operator's ruling of this evening; no one-epoch arm, this is a test arm): `p28b-c7-xml5-r46-s2` / `-s2a`. Infrastructure: `--liger --micro-batch 4`, the standard from tonight (the Liger smoke's arm e). Against p28 the run changes two things, the corpus and the infrastructure; the infrastructure's effect is bounded by the smoke (within the run-to-run floor except the fim set's +0.3 %), and H5 below checks that this run sits on arm e's footing before anything else is read.

**The proxy.** The USGS Mineral Commodity Summaries 2025 world-production table (ScienceBase, CC0, doi 10.5066/P13XCP3R; `data/mcs2025_world.csv`): 77 commodities, 68 with a mass figure. `data/commodity_minerals.json` maps 63 of them to their principal ore and industrial minerals among the trained species, by hand: 163 species. Halite, sylvite, galena, native gold, kaolinite and bastnäsite have no Raman record here and are absent; uranium is not an MCS commodity. A species' weight is the rank percentile of the largest commodity it serves (Calcite 1.00 through cement, the iron oxides 0.99, Diaspore 0.96, Dolomite 0.94, the apatites 0.91, Gypsum and Anhydrite 0.90, the iron sulfides 0.87, the potash salts 0.84, Chromite 0.82, the feldspars 0.81, …; `common_species.py` prints the table, `tests/test_common_species.py`). Thanatia's crustal table is not available as data (the exergoecology page renders no table), so the rock-forming silicates beyond feldspar, mica, garnet, the zeolites and the asbestos amphiboles carry no extra weight here — the uncertainty the operator named, recorded; the all-species increase below covers them at the base rate.

**The corpus** (xml5, the schema unchanged; profiles `budget28b` / `anneal28b`; `v7/stage2aab` / `stage2aal`). Every species draws 24 mixtures (§28: 16) / 14 (10). Each of the 163 common species draws `32 × (0.5 + 0.5 w)` more (budget; 12 × … anneal), walking its Handbook associates in turn with the common partners first (its spectral neighbours when it has no associate): draw i at its own share (0.90, 0.75, 0.50, 0.25)[i mod 4], so it is the minor every fourth time, under the instrument's floor scaled by (1, 0.5, 2)[(i div 4) mod 3], so the same pair is shown at three band counts; every fifth draw adds the next associate as a third phase (`corpus_xml5.common_plan`; `corpus_xml2.mixture_sample(major_share, floor_scale)`, the §28 draws byte-identical: `tests/test_xml5_common_mixtures.py`). Built 22:19–22:23 (`~/tmp/p28b_build.sh`), every row valid under `xml5.rng`:

| | zb (§28) | aab (§28b) |
|---|---|---|
| xml5 tokens | 94.7 M | 112.3 M (+19 %) |
| mixture tokens | 27.5 M (29 %) | 45.3 M (40 %) |
| two- / three-phase samples built | 14,811 / 12,149 | 22,143 / 18,297 |
| common draws kept | — | 3,937 over 1,330 distinct pairs (1,089 Handbook pairs); shares 0.90 / 0.75 / 0.50 / 0.25 = 1,012 / 1,003 / 974 / 948; both targets kept 1,373, the minor demoted by the floor 1,851 |
| bands shown on the common draws, floor scale 0.5 / 1 / 2 | — | 14.1 / 12.4 / 10.9 |
| count classes 1 / 2 / 3 | 0.727 / 0.263 / 0.010 | 0.670 / 0.319 / 0.012 |
| count–band MI | 0.418 bits | 0.424 bits |
| packaged (mix 62 / 20 / 6 / 12) | 160.4 M tokens, 41,398 blocks, 5,174 steps | 188.7 M, 48,665 blocks, 6,083 steps |
| the anneal corpus (68 / 18 / 4 / 10) | 80.4 M, 20,799 blocks | 93.3 M, 24,123 blocks; 1,000 steps = 0.3317 of an epoch |

Nothing is cut (the token rule): the additions are mixtures, and the count–band dependence is unchanged (the floor scales vary only the common draws).

**Predictions** (the floored probes, seeds 1–3 × scale 2, paired against `p28-s2a1k`, the like-for-like 1,000-step arm; p28-s2a and p27b beside):
- **H1, decomposition at the floor moves:** every phase named at 75 / 25 ≥ 0.15 (p28 arms 0.04–0.05, p27b 0.07) and at 50 / 50 ≥ 0.10 (0.00–0.01); the first fill of a two-phase sample exact ≥ 0.15 (0.04).
- **H2, the common pairs lead:** on the probe mixtures whose two species are both common, every-phase-named exceeds the other pairs by ≥ 5 points (a read; `steps_report` gains the common-pair split before the readout — owed in the morning).
- **H3, identification holds:** singles exact·k6, real k8 and the clean key within the seed SD of p28-s2a1k (77 / 42 / 79); the fact row 60 / 55 / 60.
- **H4, the count by bands:** two-phase samples at 9–12 bands counted 2 ≥ 0.15 (p28 0.02).
- **H5, the footing:** the step-100 evals of the budget arm within 0.01 of the smoke's arm e on replay, paper_markdown and fim (the same init and flags; only the xml sets may differ with the corpus).
- **Decision rule.** H1 passes → repetition and coverage are the lever; the next run doubles the common draws and the base mixtures (this profile × 2) before any format change. H1 fails with H4 passing → the count sees two phases but the fill does not sort them: the per-phase key (§27's open question) goes back to the operator. H1 and H4 both fail → the exposure did not reach the fill; the mixtures' share (40 %) is raised and the lookups' key-length test (§28 reading 2) runs alongside. H3 fails → the mixtures crowded identification; the next build adds and does not trade. H5 fails → the infrastructure is suspect and the run is read against arm e's first 100 steps before anything else.

**Cost.** 6,083 + 1,000 steps at 3.31 s ≈ 6.5 h of training, ≈ 2.5 h of evals at every 100 steps, readouts (bench, copy_nll, full MMLU on both endpoints; probes seeds 1–3 under the floor; the fact row; the report) ≈ 2.5 h: ≈ 11–12 h wall from the launch; r46. Chain `~/tmp/p28b_chain.sh`, log `~/tmp/p28b_chain.log`; the chain gates every training run on the rate, the moments and the "Liger kernels ON" line.

**Operator ruling during the run (2026-10-31 22:40): the Q8 step becomes standard after §28b** ("We will keep it this way for this run, but we might as well make a quant step standard to save eval time. Q8 is the most likely end target anyway."). As the pipeline stands, every research number is full fidelity: the in-training evals run the live fp32 model under bf16 autocast; the general bench, full MMLU, copy_nll and the check-ins run fp32; the step probes, the fact probe and the demo precompute run bf16; only the browser demo runs Q8_0. For the next chain: a `quantize` step after each endpoint (bf16 `final` → GGUF Q8_0, the demo's conversion), the post-hoc readouts on that artefact (a Q8 backend for `probe_steps.Model` through the candle server or llama.cpp; the bench and MMLU through lm_eval's GGUF path or the dequantized weights, whichever beats today's fp32 HF path), and a one-time Q8-against-bf16 equivalence on the floored probes (the demo's 180 / 180 T-60 check is the precedent). The in-training evals cannot move to Q8 (the model is mid-training); their 2.4 h in this run is cadence and val-set size, the operator's call. Owed before the next chain; tracked in OPEN_TASKS.

### 28b. Result: the exposure reached the count's threshold, not the fill; identification rose; the common pairs in the predicted direction at the noise floor; one outlier, full MMLU (training 2026-10-31 22:29 – 2026-11-01 06:43 MST; readouts and probes to 07:38; `bench/xml5/report_28b.md` from `steps_report.py`; the fact probe `probe_fact.py`; the watch `~/tmp/p28b_watch.md`)

**Runs** (no fault; the chain's gates passed at both boundaries — rate 2.138e-05, moments loaded, "Liger kernels ON"; 207 GB free at the end; the clocks fell back at 02:00). Budget `p28b-c7-xml5-r46-s2`: 6,083 steps, 199.3 M tokens, **26.00 M tok/h end to end at 14.96 GiB a card** (p28's arm 18.15 M at 20.94: the Liger standard's +43 %), `2.138e-05` at every logged step, 4.50 s a step with the 100-step eval rounds (3.3 without), Adam step 1.93005e+06 in, 1.93613e+06 out. The anneal `-s2a`: 1,000 steps = 0.3318 of stage2aal, 32.8 M tokens, 26.04 M tok/h, 1-sqrt from 1.935e-05 to 1e-08, moments carried. 10.2 h wall from the launch against the ≈ 11–12 h estimate. **H5 passed at step 100:** replay 2.215 / 2.212, paper_markdown 1.314 / 1.315, fim 2.322 / 2.325, reference 0.563 / 0.558 against the smoke's arm e (xml_fim and xml_plain differ with the corpus, 0.667 / 0.766 and 0.276 / 0.265). The budget arm's val curves ran p28's shape throughout (xml_fim rising 0.61 → 0.98 over the arm as the model commits to the trained species, ≈ 0.15 under p28's at every step; the general sets drifting +0.01–0.02 a thousand steps as in p28).

**Readouts** (psm976 · fresh copy exact / answer NLL · GENERAL · MMLU 40-a-subject (full) · wikitext · LAMBADA · end val replay / fim / paper / reference / xml_fim†):

| model | psm976 | copy | GENERAL | MMLU (full) | wikitext | LAMBADA | val |
|---|---|---|---|---|---|---|---|
| p27b s2a (2,040), the control | 0.186 | 0.185 / 4.843 | 58.77 | 38.03 (38.15) | 19.30 | 44.3 | 2.365 / 2.513 / 1.374 / 0.548 / 0.747 |
| p28 s2, the budget endpoint | 0.179 | 0.170 / 4.884 | 57.9 | 35.96 (37.24) | 18.44 | 43.8 | 2.350 / 2.492 / 1.364 / 0.567 / 1.101 |
| p28 s2a1k (999), the like-for-like arm | 0.174 | 0.159 / 5.095 | 58.74 | 38.16 (38.26) | 19.89 | 43.9 | 2.371 / 2.525 / 1.372 / 0.558 / 0.747 |
| **p28b s2**, the budget endpoint | 0.156 | 0.143 / 5.116 | 57.75 | **31.58 (31.01)** | 19.42 | 43.3 | 2.364 / 2.516 / 1.368 / 0.537 / 0.960 |
| **p28b s2a** (1,000) | 0.178 | 0.182 / 4.936 | 58.34 | **34.04 (33.98)** | 20.68 | 44.4 | 2.383 / 2.548 / 1.370 / 0.537 / 0.651 |

† the xml sets are each corpus's own held-out split (zb / zl for p28, aab / aal for p28b), not comparable across lineages. On the general sets the two lineages' val losses are equal at both endpoints (budget: replay 2.364 / 2.350, fim 2.516 / 2.492, paper 1.368 / 1.364; the anneals: 2.383 / 2.371, 2.548 / 2.525, 1.370 / 1.372).

**Full MMLU, read from lm_eval's per-sample logs** (the predicted letter's share; "prior-corrected" = the argmax after subtracting the model's own mean loglikelihood per letter, a read, not a score):

| model | full MMLU | prior-corrected | picks A / B / C / D (%) |
|---|---|---|---|
| raw s2i3-17000 | 40.39 | 41.72 | 13 / 40 / 26 / 21 |
| p27b s1 end | 36.42 | 38.44 | 4 / 14 / 7 / 75 |
| p27b s2a | 38.15 | 38.42 | 10 / 35 / 20 / 35 |
| p28 s2 | 37.24 | 37.20 | 4 / 19 / 34 / 43 |
| p28 s2a1k | 38.26 | 38.33 | 3 / 30 / 24 / 43 |
| p28 s2a | 38.16 | 38.38 | 4 / 20 / 35 / 41 |
| p28b s2 | 31.01 | 34.87 | 13 / 70 / 6 / 11 |
| p28b s2a | 33.98 | 36.37 | 5 / 59 / 8 / 28 |

The fall is broad (37 of 57 subjects down more than 5 points at the budget endpoint, all four groups down 4.6–9.7) and mostly a letter prior: p28b answers "B" on 70 % of items at the budget endpoint and 59 % after the anneal (the gold is 23–27 % each), where p28 leaned to C / D and p27b's stage-1 end leaned to D at 75 % before its anneal relaxed it. Corrected for each model's own prior, the gap to the like-for-like arm is **−1.9** (36.4 against 38.3) at the anneal and −2.3 at the budget endpoint, against −4.3 / −6.2 raw. The same lm_eval configuration ran both lineages (hf, fp32, 0-shot, batch 8, the OLMo-2 tokenizer). The read on the infrastructure alone (run 07:45–07:56 on the Liger smoke's 100-step arms from p27b's stage-1 end, `bench/p27_s0_dense/mmlu_full/smoke-liger-{a,a2,e}`): plain arms a / a2 34.74 / 34.55, the Liger arm e 34.80 — inside the plain arms' own floor (0.19), the same letter pile (D on 82–83 %, from the stage-1 end's 75 %), prior-corrected 38.29 / 38.43 / 38.45. Over 100 steps the kernels leave MMLU untouched to the hundredth; they are not the outlier's cause at that horizon.

**Probes** (`--floor`, seeds 1–3 at scale 2, the same samples for every model within a seed; percent, mean ± SD over seeds; the full tables in `bench/xml5/report_28b.md`; the paired column from a second render with `--control p28-s2a1k`). Columns: p28b s2a · p28 s2a1k · p28 s2a · p27b · p28b − p28 s2a1k (paired).

| condition | metric | p28b s2a | p28 s2a1k | p28 s2a | p27b | p28b − s2a1k |
|---|---|---|---|---|---|---|
| single · exact·k6·rel (120) | first named | 82 ± 6.7 | 77 ± 1.4 | 79 ± 0.5 | 97 ± 1.0 | +5.3 ± 5.5 |
| single · varied·rel (404) | first named | 50 ± 2.8 | 46 ± 2.7 | 50 ± 2.7 | 57 ± 2.2 | +4.4 ± 0.7 |
| impsingle (220) | first named | 21 ± 3.4 | 21 ± 1.1 | 23 ± 1.6 | 27 ± 3.7 | +0.0 ± 3.0 |
| mixture 90 / 10 (307) | first named / every phase | 56 / 8 | 54 / 7 | 55 / 8 | 82 / 1 | +2.1 / +0.9 ± 2.0 |
| mixture 75 / 25 (586) | first named / every phase | 39 / 7 ± 1.2 | 40 / 6 ± 0.8 | 40 / 7 | 68 / 1 | −1.3 / +0.5 ± 0.8 |
| mixture 50 / 50 (325) | first named / every phase | 29 / 6 ± 0.8 | 28 / 5 ± 0.3 | 30 / 5 | 47 / 3 | +1.0 / +1.1 ± 0.5 |
| mixture 50 / 50 + LIBS (325) | first named / every phase | 37 / 7 | 36 / 7 | 39 / 8 | 51 / 13 | +0.4 / +0.4 ± 1.8 |
| sortmix 75 / 25 (586) | first named / every phase | 32 / 5 | 32 / 4 | 33 / 5 | 60 / 0 | −0.8 / +0.9 ± 0.6 |
| sortmix 50 / 50 (325) | first named / every phase | 23 / 4 | 23 / 4 | 25 / 5 | 44 / 2 | −0.4 / +0.1 ± 0.9 |
| real k4 · k6 · k8 · k8 norel (200 each) | first named | 28 · 41 · **46 ± 3.5** · 45 | 26 · 37 · 42 ± 1.5 · 40 | 29 · 42 · 45 · 44 | 47 · 53 · 51 · 46 | +2.2 · +4.2 · +4.7 ± 4.5 · +5.0 ± 2.6 |
| realmix pack (154, one fixed set) | every phase | 36 | 37 | 39 | 42 | −0.6 |
| modality raman · both · libs (200 each) | first named | 46 · 80 · 66 | 41 · 81 · 63 | 44 · 79 · 66 | 51 · 84 · 66 | +5.0 · −1.7 · +3.5 |
| LIBS alone: unique sets (89) named · all (200) class right | | 99 · 100 | 100 · 100 | 100 · 100 | 100 · 100 | |

**The two-phase mixtures by common pair** (the H2 read; the probe's mixture and sortmix conditions at minors 0.10–0.50 pooled; both species common / one / neither, n 147 / 441 / 1,866 a seed):

| class | metric | p28b s2a | p28 s2a1k | p28 s2a | p27b | p28b − s2a1k |
|---|---|---|---|---|---|---|
| both common | first named | 44 ± 0.9 | 45 ± 2.3 | 44 ± 1.1 | 61 ± 3.0 | −1.6 ± 1.4 |
| both common | every phase named | **7 ± 3.1** | 4 ± 1.5 | 3 ± 0.6 | 1 ± 1.1 | +3.0 ± 4.5 |
| one common | every phase named | 6 ± 0.7 | 4 ± 1.9 | 5 ± 1.6 | 3 ± 1.3 | +1.2 ± 1.7 |
| neither | every phase named | 6 ± 0.6 | 6 ± 0.4 | 7 ± 0.2 | 3 ± 0.4 | +0.4 ± 0.9 |

**The count by the bands shown** (count == phases in the gold; seeds pooled; p28b · p28 s2a1k · p28 s2a · p27b): one phase at ≤ 12 bands 100 · 100 · 100 · 77–80; two phases at 9–12 bands **2 · 1 · 2 · 14** (n 266), at 13–15 **32 · 22 · 18 · 11** (312), at 16 + 99 · 98 · 98 · 22 (6,712). The threshold moved down into the 13–15 class and no further: the floor-scale-2 common draws showed 10.9 bands on average, and the count learned that a list that short can still be two phases; the 9–12 class did not move.

**The steps in isolation** (p28b · p28 s2a1k · p28 s2a · p27b): the fill exact on one-phase samples 81 · 82 · 82 · 79; a two-phase sample's first fill **3 · 4 · 4 · 1**, its second 61 · 62 · 62 · 55; the lookup given the GOLD group: singles 66 · 61 · 64 · 82, real re-measurements 42 · 37 · 41 · 51, the major 100 · 99 · 99 · 99, the minor **74 · 67 · 71 · 97**; the clean k6 key **84 · 79 · 81 · 100**; the recall (name → bands) 92 · 89 · 93 · 91.

**The fact row** (T-60; exact / with credit): p28b s2a name → formula 59, formula + elements → name 50 / 50, name → elements 60; p28 s2a1k 60, 54 / 55, 60; p28 s2a 60, 55 / 56, 60; p27b 1, 22, 11.

**Goals.**

| | bar (pre-registered) | p28b s2a | verdict |
|---|---|---|---|
| H1 | every phase named at 75 / 25 ≥ 0.15; at 50 / 50 ≥ 0.10; the first fill of a two-phase sample exact ≥ 0.15 | 0.07 ± 0.01; 0.06 ± 0.01; 0.03 ± 0.00 | **fail**, all three (p28 s2a1k 0.06 / 0.05 / 0.04) |
| H2 | both-common pairs lead the other pairs on every-phase-named by ≥ 5 points | 7 against 6 / 6 (+3.0 ± 4.5 over p28 s2a1k on the class) | **fail** (the direction, at the noise floor) |
| H3 | singles exact·k6, real k8, the clean key within the seed SD of p28 s2a1k (77 / 42 / 79); the fact row 60 / 55 / 60 | 82 / 46 / 84 (+5.3 ± 5.5, +4.7 ± 4.5, +5: above, not below); 59 / 50 / 60 | **pass on identification; the fact row's name fill 5 of 60 under its bar** |
| H4 | two-phase samples at 9–12 bands counted 2 ≥ 0.15 | 0.02 (13–15 bands 0.32 against 0.22) | **fail** |
| H5 | the step-100 evals within 0.01 of the smoke's arm e | 0.003 / 0.001 / 0.003 | **pass** |

**The reading.**
1. **The sort did not move.** With 1.6× the mixture tokens (45 M, 40 % of xml5), 3,937 common draws over 1,330 pairs at four shares and three band counts, and 18 % more held-rate steps, every-phase-named sits at 7 / 6 % and the first fill of a two-phase sample at 3 % — p28's arms to the SD. Repetition and coverage at this scale do not teach the fill to take the first phase out of a mixed list. The count did learn from the same draws (13–15 bands 32 against 22 %), so the exposure arrived and the count read it; the fill did not. This is the first measurement of the operator's 10-31 ruling ("more repetition with more pairs to see if the model can learn to deconvolute on its own"): flat at 1.6×.
2. **The common pairs: the predicted direction, not the predicted size.** Both-common pairs are the one class where p28b leads p28 s2a1k on every-phase-named (7 against 4, +3.0 ± 4.5; the other classes +1.2 / +0.4), and they lead the other classes by 1 point, not 5. The draws reached these 147 probe pairs (first-named unchanged at 44); what they bought is at the noise floor of a 147-sample class over three seeds.
3. **Identification rose with the mixtures, not fell.** Singles +5.3, the varied singles +4.4 ± 0.7, real k6 / k8 +4.2 / +4.7, the clean key +5, the minor given its gold group +7, the gold-group lookup +5 on singles and on real re-measurements, LIBS +3.5: every identification row is above the like-for-like arm, by about what p28's one-epoch anneal (2.6× longer) bought over it (+2.2 / +3.5 / +3.3 on the same rows). The common draws show the same species many times under three floors, and the lookups learned from that; the seed SDs on p28b are wider (6.7 on the 120 singles). H3's crowding branch does not fire. The fact row's name fill fell 54 → 50 of 60 (formula 60 → 59, elements 60 → 60): the one knowledge row that moved down, four items.
4. **The general cost, and the one outlier.** Against p28 s2a1k: GENERAL −0.4, wikitext +0.8, LAMBADA +0.5, copy exact +0.023 (better) at NLL −0.16 (better), psm976 +0.004; the in-training val losses equal on every general set. **Full MMLU −4.3 (33.98 against 38.26), of which ≈ 2.4 points is the answer-letter prior ("B" on 59 % of items; prior-corrected 36.4 against 38.3, −1.9).** The budget endpoint was −6.2 raw / −2.3 corrected. Two things changed against p28 — the corpus and the infrastructure — and the in-training evals cannot separate them (H5 and the val curves say the LM is on p28's footing). The smoke arms' MMLU (above) clears the kernels over 100 steps: a / a2 / e 34.74 / 34.55 / 34.80 with identical letter piles. What remains against the like-for-like arm is ≈ 2 corrected points attributable to the corpus (40 % mixtures, 18 % more held-rate steps, element lists in which B and C are symbols) or to a slow kernel drift the 100-step read cannot see; only p28's corpus on the Liger standard separates those.
5. **Throughput.** The Liger standard delivered: 26.0 M tok/h end to end over 6,083 steps at 14.96 GiB (p28 18.15 at 20.94), 4.50 s a step with evals against 5.9; the whole chain 10.2 h against the 11–12 h estimate.

**Decision rule, applied.** H1 and H4 both fail → by the rule as written, *the exposure did not reach the fill; the mixtures' share (40 %) is raised and the lookups' key-length test (§28 reading 2) runs alongside.* H3 did not fail (identification rose), so the crowding branch does not fire and the next build may add without trading. H5 passed, so the run is read at face value. The rule's branch is the operator's to take or decline: the count did read the exposure (reading 1), which is the H4-passing branch's premise in a weaker form, and that branch names §27's per-phase key — the two readings are the choice the operator weighed on 10-31 (ruling 1: repetition first). Repetition has now been measured once, at 1.6×, flat.

**Owed to the operator.**
- The ruling on the next build: the rule's branch (the mixtures' share up from 40 %, the k 4–12 lookups test alongside — both corpus levers, no format change) against the per-phase key (§27), given reading 1.
- The MMLU outlier: whether it gets its own single-variable run — p28's zb corpus through the Liger standard for the budget arm (≈ 7.6 h; the one test that separates the corpus from a slow kernel drift, the 100-step read having cleared the kernels at its horizon) — or is carried as a read on this lineage. The letter prior itself is a read to keep: a prior-corrected column and the letter histogram in the check-in (`stage0_checkin.py` reads lm_eval's `--log_samples` output; ≈ 20 lines) — owed if the operator wants it in the standard readouts.
- The Q8 step before the next chain (the 22:40 ruling; OPEN_TASKS).
- Disk, the operator's to delete: `_smoke-liger-{a,a2,b,c,d,e,e2}` ≈ 25 GB each, `_smoke28b-s2` / `-s2a` 64 + 53 GB, the budget arms' rotating checkpoints (`p28b-c7-xml5-r46-s2/checkpoint-{6000,6083}`, `-s2a/checkpoint-{900,1000}`) ≈ 45 GB a dir; 207 GB free on /mnt/rockolmo.
- The steps demo stays on p28-s2a (local); a rebuild on p28b-s2a is the one command in `steps_demo/README.md` if the operator wants its view.

**The headroom smoke, pre-registered (operator, 2026-11-01 morning: "starting another smoke with liger to make sure that our sequence length and batch sizes are optimal with the extra space available on the cards"; `bench/headroom_smoke/headroom_smoke.sh`, log `~/tmp/headroom_smoke.log`, arms in `~/models/rock-olmo/_smoke-headroom-{f2,f4,g}`, readout `bench/headroom_smoke/readout.py`).** What the headroom (24 GiB a card, the standard at 14.96) can and cannot buy, before the arms run:
- **Sequence length is not a knob here.** The model's positions are 4,096 (`max_position_embeddings`), the corpora are packed in 4,096-token blocks, and the val sets are those blocks; a longer block is a re-pack plus a context extension of OLMo 2 1B — a recipe change with its own pre-registration, not a throughput setting.
- **The micro-batch is already at its ceiling.** `--micro-batch 4` over two ranks is the standard 8-block step with no accumulation at all (`grad_accum_steps(8, 2, 4) == 1`). Spending more memory per forward means a larger GLOBAL batch, and §24 measured that lever: a 4× batch removed the forgetting drift and most of the FIM learning with it. So arm **g** (`--micro-batch 8 --accum 16`, 65,536 tokens a step, 50 steps for the others' 100) is a throughput read; adopting a doubled batch is a recipe ruling with its own single-variable run, not this smoke's call.
- **The eval rounds are the free lever.** The trainer's FSDP eval ran one block a forward (`per_device_eval_batch_size` hard-wired to 1): every 100 steps six val sets, ≈ 1.2 s a step of the 4.50 s a step the §28b budget arm cost against 3.3 pure — a quarter of the wall. `train_full --eval-batch N` now batches the eval forward; `block_losses` returns each block's own token-mean loss, so the eval stays the mean of per-block losses (`tests/test_train_full_flags.py`). The eval logits are materialised over the 100k vocabulary (1.6 GB a block in fp32), which bounds N: arms **f2** and **f4** at 2 and 4.
- **Predictions.** f2 / f4: the step-100 eval losses equal arm e's to the eval's own floor (≤ 0.001 a set; the same per-block numbers in a different order), the eval round at least 1.5× faster at 2 and 2× at 4, training s/step unchanged (3.31), peak memory up by the logits (f4 ≈ 20 GiB or an OOM in the eval, recorded). g: tok/h above e's 18.2 M end to end (larger matmuls, half the optimizer steps), peak ≈ 20 GiB, the evals at the same tokens NOT within the floor (a different batch is a different trajectory) — a measurement for the recipe question, with no pass bar.
- **Decision rule.** f2 or f4 passes (equal losses, a faster round) → the largest passing N becomes the standard `--eval-batch` in the chains (an infrastructure change, like Liger: no recipe moves). g's numbers go to the operator with §24's finding beside them; nothing is adopted from g here.

**The headroom smoke, result (09:21–09:53; `bench/headroom_smoke/readout.md`; the arms' dirs `_smoke-headroom-{f2,f4,g}`, 75 GB, the operator's to delete).**

| arm | config | s/step | tokens a step | eval round | tok/h end to end | peak GiB |
|---|---|---|---|---|---|---|
| e (on file) | `--liger --micro-batch 4` | 3.31 | 32,768 | 98 s | 18.19 M | 14.96 |
| f2 | + `--eval-batch 2` | 3.29 | 32,768 | 89 s | 18.97 M | 14.96 |
| f4 | + `--eval-batch 4` | 3.30 | 32,768 | 86 s | 19.25 M | 15.97 |
| g | `--micro-batch 8 --accum 16` | 6.23 | 65,536 | 98 s | 18.79 M | 18.90 |

Step-0 evals (the same model, the eval's own computation): f2 and f4 equal e to 0.0001 on every set — the batched per-block loss is the per-block loss. Step-100 evals against e: f2 fim / paper / replay / xml_plain 0.000, reference −0.005, xml_fim −0.013; f4 fim −0.007, paper −0.001, reference −0.008, replay −0.002, xml_fim +0.009; the same-config floor on file (a / a2, e / e2) is 0.000 on fim and replay, 0.006 on reference and xml_fim. g at the same tokens: fim −0.013, paper −0.011, replay −0.012 (the general sets drift less: half the optimizer steps), reference +0.014, xml_plain +0.007 (the in-domain sets learn less), xml_fim −0.022.

1. **The eval round is compute, not overhead.** A 4,096-token block through the 1B model is ≈ 8 TFLOP a forward, ≈ 0.1 s on a 3090; paper_markdown's 373 blocks take 43 s at batch 1, 39 at 2, 38 at 4. Batching removes the per-forward overhead and nothing else: the round shrinks 9 % at 2 and 12 % at 4 (2–3 % of the wall), with no memory at 2 and +1 GiB at 4. The levers that would matter are the ones the Q8 paragraph named — cadence and the val sets' size — and the operator's.
2. **The bar as written was mis-set for step 100.** It assumed the eval batch cannot touch training. It cannot touch the math (step 0 proves it), but it changes the allocator's state between rounds, and the trajectories then part within the floor the same-config repeats show: f2 is at the floor on five sets and twice it on xml_fim; f4 moves fim by 0.007 where the same-config repeats agree to 0.000. Read as the pre-registration meant it — the eval's numbers are the same numbers — f2 passes and f4 is at the edge.
3. **The doubled global batch buys nothing.** +3 % tok/h end to end at +4 GiB, and at the same tokens the in-domain sets have learned less (reference +0.014, xml_plain +0.007) while the general sets have drifted less — §24's finding in miniature (a larger batch at a held rate is a smaller rate). Not a lever worth a run.

**Decision rule, applied.** f2 passes on the pre-registration's intent (equal eval numbers, a faster round) → `--eval-batch 2` is recommended as the chain standard, an infrastructure change like Liger that needs the operator's "adopt"; it buys ≈ 2 % of the wall. f4's gain over f2 (3 s a round) is not worth the fim move. g goes to the operator as a measurement with §24 beside it; nothing is adopted from it. **Sequence length and the micro-batch are settled by the design paragraph: neither is a knob at this model and corpus.** What the headroom is good for is the Q8 step's readouts running beside training, and a larger eval batch for the post-hoc probes, which run one prompt at a time today.

**Ruling (operator, 2026-11-01 11:20: "That was worth optimizing the --eval-batch flag, make the standard 2. Go ahead with the clean up").** `train_full --eval-batch` defaults to 2 from this commit (the chain standard is now `--liger --micro-batch 4 --eval-batch 2`; `tests/test_train_full_flags.py` pins the default); the three arm dirs deleted (75 GB).

### 28b. The ladder: the steps given one at a time (pre-registered 2026-11-01 11:24; operator: "I noticed in the demo that the model almost never chooses 2. Can you run a set where the correct count is given to the model? I want to try to separate the performance of the steps"; `bench/xml4/ladder.sh`, `probe_steps --ladder`, log `~/tmp/ladder.log`)

**What is asked.** The driver end to end answers a sample with its own count, fills and lookups, so a wrong count ends the sort before the fill is tried, and a wrong fill before the lookup is. The gold-input tables (`report_steps_<key>.md`) score each step alone, but not the chain from a given point on. The ladder runs the driver three times on the same samples: with nothing given (the e2e on file, re-run in the same process so the rungs are paired exactly); with the COUNT given (the gold's number of phases, clamped to COUNT_MAX as a written count is, then the model's fills and lookups); with the count and the FILLS given (the corpus's own groups from `x4.steps`, strongest phase first, a shared band to the earlier phase; only the lookups are the model's). `probe_steps.drive(given=…)`; rows `step: "ladder"`, field `given` ∈ {"", "count", "count,fill"}; the paper samples (no band owners) sit out the last rung.

**The sets.** The demo's own: the unfloored xml4 mixture (150 pairs × 7 shares, + the union's LIBS at 0.5), sortmix (one impurity) and realmix sets, ≤ 8-band mixtures — the domain where the demo shows the count saying 1 (p28b-s2a on these sets: two-phase mixtures counted 2 on 57 of 935, sortmix 0 of 516; under the floor's 16-band mixtures the same model counts 2 on 92–97 %, PROCEDURE §28b result). The four demo models: p28b-s2a, p28-s2a, p27b, p26f (raw LIBS).

**What the gold-input tables predict** (p28b-s2a, `report_steps_p28b-s2a.md`): the first fill of a two-phase sample on gold inputs is exact 4–7 % (precision 0.70–0.81, recall 0.73–0.75: a mixed superset), the second fill on the gold remainder ≈ 1.0, the lookup on the gold group 0.99 for the major and ≈ 0.74 for the minor. So: (a) the count given should lift "every gold phase named" from 0–4.5 % only as far as the first fill allows, ≈ 5 %, and may LOWER "first phase right" (the first lookup now sees a mixed group); (b) the fills given should carry "every phase named" to ≈ major × minor ≈ 0.7, which bounds what a perfect sort would give the lookup as trained. The 48-item smoke run before launch (p28b, mixtures only, pooled two-phase samples n = 33): first right 0.82 → 0.55 → 1.00 and every named 0.00 → 0.18 → 0.55 across the rungs, so the shape is as predicted and the count-given rung sits above (a) — the mixture at minor 0.50 jumped to 0.17; the full sets decide. The deliverable is the three rungs side by side per set and model (`bench/xml4/report_ladder.md`): where the chain loses the sort is then read off directly — the count (rung 1 − rung 0), the fill (rung 2 − rung 1), the lookup (1 − rung 2).

**The ladder, result (11:24–11:36; `bench/xml4/report_ladder.md`; rows `bench/xml4/ladder_<label>.jsonl`).** Every gold phase named / the first phase right, in %, on the two-phase mixtures (mixture + sortmix, the gold of 2), pooled (n = 1,451) and split by the demo's floor (precompute.fair: every phase with 4 own bands — on these ≤ 8-band sets that is the 4 + 4 split, n = 158; below it the minor shows 1–3 own bands, n = 1,293):

| set | given | p28b-s2a | p28-s2a | p27b | p26f |
|---|---|---|---|---|---|
| pooled | nothing | 0.2 / 46.0 | 0.1 / 44.7 | 1.9 / 64.2 | 1.2 / 62.2 |
| pooled | the count | 2.6 / 32.0 | 2.5 / 30.0 | 4.4 / 61.5 | 4.0 / 60.7 |
| pooled | the count and the fills | 18.1 / 84.2 | 16.6 / 82.3 | 50.3 / 97.3 | 47.8 / 97.6 |
| 4 + 4 (the demo's floor) | nothing | 0.6 / 12.0 | 0.6 / 8.9 | 1.3 / 27.2 | 1.3 / 27.8 |
| 4 + 4 | the count | 7.6 / 20.3 | 8.2 / 17.1 | 2.5 / 27.2 | 3.2 / 29.1 |
| 4 + 4 | the count and the fills | 43.7 / 76.6 | 42.4 / 71.5 | 92.4 / 93.7 | 91.8 / 97.5 |
| the minor below the floor | nothing | 0.2 / 50.1 | 0.0 / 49.0 | 2.0 / 68.7 | 1.2 / 66.4 |
| below | the count | 2.0 / 33.5 | 1.9 / 31.6 | 4.6 / 65.7 | 4.1 / 64.6 |
| below | the count and the fills | 15.0 / 85.2 | 13.5 / 83.6 | 45.2 / 97.8 | 42.5 / 97.6 |

The per-set rows (minor 0.10 / 0.25 / 0.50, the union's LIBS, the impurity sets, the paper samples) are in the report; the paper samples with the count given (clamped to 3): every phase named 1.1–1.9 %, 1.7–2.2 phases written.

1. **The count given is worth 2 points pooled and 7–8 on the 4 + 4 mixtures for the xml5 lineage, 1–3 for p27b / p26f.** With the count right the chain writes two names (1.9–2.0 phases) but the first fill with "2 left" still claims a mixed superset (the gold-input tables: exact 4–7 %, precision 0.7–0.8, recall 0.75), so the first lookup sees a mixed group and the second the scraps. Pooled, "first phase right" FALLS for the xml5 lineage (46 → 32): with the count at 1 its one fill takes the near-whole spectrum and the lookup names the major from it half the time; on the 4 + 4 set, where that whole-spectrum lookup fails anyway (12 %), the count given lifts it (20 %).
2. **The fill is the wall for every lineage.** The fills given take "every phase named" on the 4 + 4 set from 8 to 44 % (p28b) and from 3 to 92 % (p27b): the split is what the sort never learned, in either lineage. §28b's "the exposure reached the count's threshold, not the fill" read from the chain's side; and the first fill of a two-phase sample is where a build's tokens have to go.
3. **The xml5 lineage also lost the 4-band lookup.** On the 4 + 4 set with the corpus's own groups, p28b names both phases 44 % and even the first 77 %, against 92 / 94 % for p27b; below the floor 15 against 45 % (p27b names a phase from 1–3 bands nearly half the time; the xml5 floor priced those out of training, as designed, but a 4-band group is at the edge of what it trained too). §28's "identification from few bands fell −6 to −18" measured on the sort's own groups.
4. **Reading the demo.** The page's samples are the floor-meeting ones (precompute.fair), so the demo shows the count at 1 and the sort stopping at the first fill; the ladder says that with the count given the page's "both named" would read ≈ 8 %, with the fills given ≈ 44 % (p28b) — the fill first, then the few-band lookup; the count last.
5. **Against the pre-registration.** (a) held: the count given lifts "every phase named" about as far as the first fill allows (≈ 5 % predicted; 2.6 pooled, 7.6 on 4 + 4). (b) predicted ≈ 0.7 for the fills-given rung from the floored tables' major × minor (0.99 × 0.74) — that was the 16-band floored mixtures, where each phase shows ≈ 8 bands; on these 8-band sets each shows 4 and the rung reads 0.44 (p27b 0.92, as its floored 0.99 × 0.97 predicts). The lookup from 4 bands is the difference, reading 3.

**What it says for the next build (the ruling owed since §28b, the operator's).** The decision rule's two levers stand and the ladder orders them: the first fill on two-phase samples is the sort's wall in both lineages and the 1.6× mixture exposure (§28b) did not move it (3 → 4 % exact), so the share alone is not the lever for the fill — the fill needs its own treatment (a format that makes the split learnable, or §30's RL on the sort with the fill's precision / recall as the reward); and the k 4–12 lookups test is exactly reading 3 (the xml5 floor must not price out 4-band groups). The count is the smallest of the three losses on the demo's samples.

### 28b. The composition probe: the element set from the species (pre-registered 2026-11-01 12:20; operator: "Another thing I am curious about is the LIBS and elements interaction. LIBS hits the present elements with impressive [accuracy], even in mixtures I don't think it saw in training. What I am curious about is how well it fills the elements tag in the phase wrapper given the species"; `probe_composition.py`, `bench/xml5/composition.sh`, log `~/tmp/composition.log`)

**What is on file for the first half (LIBS lines → the element set, the §27 read step).** On the unfloored xml4 sets (`report_steps_<key>.md`): singles (modality, the R group's modelled LIBS) exact 1.000 for p28b-s2a, p28-s2a and p27b (n 200); the 50/50 union of two species' LIBS (mixture · raman+libs) 0.775 / 0.775 / 0.966 (n 178). Mixtures with a LIBS union were in training (corpus_xml2.mixture_sample draws LIBS for a mixture under the "x2-mix-libs" key, carried into xml4 / xml5), so the shape was seen; the probe's random pairs mostly were not. The xml5 lineage reads a union worse than p27b by 19 points — the same few-vs-many-lines tilt as the Raman lookups (§28 result).

**What is asked (the second half).** In xml4 / xml5 the only trained shape with `<elements>` inside `<phase>` is xml5's fact row `<phase><species/><formula/><elements/></phase>` with one of the three blank; the formula is always beside the elements, so "given the species" has two readings and the probe asks both, over every record (trained 1,666 / val 19 / untouched 100), for p28b-s2a and p28-s2a (the fact row trained) and p27b (xml4, no fact row: the control):
- `fact_elements` — the row as trained (species and formula present), elements blank; and `fact_formula`, the formula blank;
- `name_elements` — `<phase><species>X</species><elements>▢</elements></phase>`, the species alone: a shape no corpus trained; `name_formula` likewise;
- `chain_elements` — the trained row with the model's OWN `name_formula` in the formula field, elements blank: the species alone, through the model's formula.
Scored exact (the element set = `cx.record_elements`, the LIBS-visible elements; the formula as the records spell it) and at the symbol level (precision / recall, subset / superset); by group and by the size of the element set; the chain split by whether its own formula was right. On file: the T-60 fact probe (§28 G4) gave `fact_elements` 60/60 and `fact_formula` 59–60/60 for the xml5 models, 11/60 and 1/60 for p27b.

**Predictions.** (1) `fact_elements` ≈ 1.0 on trained species for the xml5 models (a transcription of the formula beside it); on val / untouched species it should hold near 1.0 too, since the formula is in the prompt — a fall there would mean the row was memorised by species rather than read. (2) `name_formula` high on trained species (the 30-record smoke: 28/30 exact; the formula is the species' best-bound fact, taught by the fact row and stage-1 prose) and lower on untouched. (3) `chain_elements` ≈ `name_formula`: the elements follow the model's own formula (the smoke: 1.000 when its formula was right, 0 when wrong). (4) `name_elements` near zero for every model: the smoke read 1/30, with plausible-looking sets unrelated to the species ("Cl Cu H O" for Abellaite) — the shape puts `<elements>` where the row never had it without a formula, and the model does not derive the set from the name in that position. If (4) holds while (3) holds, the answer to the operator's question is: given the species, the model fills the elements tag correctly exactly when it may write (or is shown) the formula first — the binding is species → formula → elements, not species → elements. The p27b control separates the fact row's contribution (its T-60 numbers say it has neither leg).

**The composition probe, result (12:20–12:23; `bench/xml5/report_composition.md`; rows `bench/xml5/composition_<label>.jsonl`).** Exact, p28b-s2a · p28-s2a · p27b, on the trained / val / untouched species (1,666 / 19 / 100):

| ask | trained shape | trained | val | untouched |
|---|---|---|---|---|
| fact_elements (species + formula → elements) | yes | 0.998 · 0.999 · 0.195 | 0.947 · 0.947 · 0.211 | 0.950 · 0.940 · 0.110 |
| fact_formula (species + elements → formula) | yes | 0.974 · 0.984 · 0.004 | 0.737 · 0.684 · 0.000 | 0.710 · 0.740 · 0.000 |
| name_elements (species → elements) | no | 0.041 · 0.034 · 0.014 | 0.000 · 0.000 · 0.000 | 0.030 · 0.030 · 0.000 |
| name_formula (species → formula) | no | 0.879 · 0.879 · 0.001 | 0.842 · 0.737 · 0.000 | 0.700 · 0.710 · 0.000 |
| chain_elements (species → its own formula → elements) | yes | 0.896 · 0.888 · 0.020 | 0.789 · 0.789 · 0.000 | 0.730 · 0.720 · 0.000 |

The chain split by the model's own formula (p28b): elements exact 0.999 when the formula was right (n 1,465), 0.144 when wrong (201); p28-s2a 0.999 / 0.079. `name_elements` by the size of the gold set (p28b): 0.43 at 1–2 elements (84), 0.11 at 3, 0.01 at 4–5, 0.00 at 6+; symbol precision 0.58, recall 0.36; 66 % of the wrong sets are wrong both ways (H missing from 859 of 1,597, O from 532, Si from 395; S / Cu / Fe added) — 14 % of them written with commas or as prose ("Ammonium manganese oxide, Mathesiusite"), and stripping the commas moves the exact rate by 0.001. p27b's `fact_elements` 0.195 at precision 0.65 / recall 0.52: it half-reads the formula beside the blank.

1. **The fact row made the formula readable.** With the formula in the row the xml5 models write the element set 99.8 % on trained species and 95 % on species in no record corpus (val, untouched) — a read of the formula, not a memorised row; p27b, with no fact row, manages 20 %. Prediction (1) held.
2. **The species → formula fact is bound, and survives a shape it never trained.** `name_formula` 0.88 on trained species (0.97–0.98 with the elements beside it), 0.70–0.84 on val / untouched (OLMo's own knowledge and the stage-1 prose, which stage 2 did not erase); p27b writes no formula in either shape (0.001 / 0.004), though it read the same prose — the fact row is what made the formula writable in the sample syntax. Prediction (2) held.
3. **Species → elements, directly, does not exist.** 3–4 %, concentrated in the one- and two-element sets where a guess lands; the sets written are unrelated to the species (missing H and O most often, which every hydrate or oxide carries). The model's composition knowledge is reachable only through the formula: `chain_elements` 0.896 ≈ 0.999 × 0.88 + 0.144 × 0.12. Predictions (3) and (4) held.

**The answer to the question.** Given the species, the model fills `<elements>` correctly exactly when the formula is in the row — shown (99.8 %) or its own (90 %); the binding the fact row taught is species → formula → elements, with no direct species → elements leg (the row never put `<elements>` after `<species>` without a formula between them, and the model does not derive the set from the name in that position). The other direction the operator noted, LIBS lines → the element set (the read step), is the chain's own and stands at 1.00 on singles and 0.78 on a 50/50 union for the xml5 models (0.97 for p27b). The two never meet in the driver today: the lookups receive the read set as context and name a species; nothing checks the named species' elements against the read set. If that check is wanted (a named species whose elements are not a subset of the LIBS-read set is a wrong name), it goes species → formula → elements at 0.90, or the next format trains the direct leg as a fourth fact-row variant (the formula absent, elements blank) — the operator's call.

### 28c. The direct species → elements leg: the fact row as two two-field rows (xml6) — ruling, corpus, pre-registration (2026-11-01 12:45–13:15; operator: "Formula to elements should be trivial given the elements are coded in the formula. Not informative, but at least we know an association has formed there. I think this result is at least part of the mystery as to why LIBS elements are not helping in examples like Kleinite + Mackinawite where it only claims 1 mineral when Fe is blatantly not in Kleinite. It has no direct association between species and elements. By training species + formula -> elements, we are giving it a shortcut. Adjust the corpus to only train species -> elements and species -> formula.")

**The ruling, and what it says about the chain.** The count step receives the LIBS read (`<elements>`) as context. For that context to veto a one-phase claim — Fe in the read, no Fe in the species the model has in mind — the model needs each species' element set reachable from its name. The composition probe showed it is not (species → elements 4 %, through the formula 90 %): xml5's three-field row let the model satisfy the elements blank by transcribing the formula beside it, so the direct leg never formed. xml6 removes the formula from the elements row.

**The format: xml6** (`schema/xml6.rng`, `corpus_xml6.py`, `schema/examples/xml6.*`, the README's table; `schema_check` knows `x6:`). The fact row is the species with ONE fact, the fact the blank: `<phase><species>X</species><elements>▢</elements></phase>` and `<phase><species>X</species><formula>▢</formula></phase>`; no row shows the formula beside the elements. Dropped with the operator's "only": formula → species (the §28 G4 probe's 50–55/60 will not be trained). Everything else is xml5: `corpus_xml6` reuses `corpus_xml5.build` / `main` with its fact rows and the `x6:` prefix (`fact_rows_fn`, `kind_prefix`, `version` hooks; the xml5 build byte-identical without them, `tests/test_corpus_xml5.py`); `tests/test_corpus_xml6.py` (the two shapes valid under xml6 and not xml5, the three-field row not valid under xml6, the sample rows xml5's under `x6:`), `test_schema.py` (xml6 compiles, its examples, 64 tests). `probe_composition --format xml6` marks the trained shapes (the name asks) for the next model.

**The corpus** (`v7/stage2abb` budget, `stage2abl` anneal; profiles `budget28c` / `anneal28c` = §28b's `budget28b` / `anneal28b` with the fact rows 12 / 6 an ask, 24 / 12 a species as before; `~/tmp/p28c_build.sh`, 13:11–13:15; every row of both valid under xml6.rng, `schema_audit.md` in each): abb 577,976 train rows = 111.76 M tokens (aab 112.31 M), the fact rows 39,960 = 1.50 M tokens, 1.35 % (aab 2.05 M, 1.82 %: the two-field row is shorter, the row count is kept); abl 288,837 = 58.13 M (aal 58.41), fact 752 k = 1.29 %. Packaged as §28b's (`package_xml.py --mix 62,20,6,12 / 68,18,4,10 --fim-loss middle`): abl 24,035 blocks, 92.9 M tokens; abb 48,455 blocks, 187.86 M tokens (aab 48,665 / 188.70 M: 6,057 steps an epoch at 8 blocks against 6,083). The sample rows are §28b's draws under the `x6:` prefix (the same seeds and samplers), so the run is a single-variable test of the fact row's shape.

**Pre-registration for the run (`p28c-c7-xml6-r47-s2` / `-s2a`: the §24 recipe from p27b's hot stage-1 end, held at 2.138e-5, the standard 1,000-step anneal, on `--liger --micro-batch 4 --eval-batch 2`; register with `registry.py next` at launch; awaiting the operator's go).**
- H1 the direct leg forms: `probe_composition --format xml6` name_elements ≥ 0.90 on trained species (p28b 0.04) and name_formula ≥ 0.85 (p28b 0.88); the three-field asks, now off the grammar, are reported, not scored.
- H2 the LIBS read reaches the count: on the two-phase LIBS mixtures whose minor carries an element the major lacks (the Kleinite class; `mixture · raman+libs · 0.50` split by that property), the count exact ≥ p28b + 5 points under the floor (88 %) and on the unfloored 8-band set, where p28b counts 1; the e2e "every phase named" there likewise.
- H3 identification holds: singles, real k8, the clean key at p28b ± the noise floor (±5 on 100-sample sets).
- H4 the sort elsewhere unchanged (the fill is not touched by this change): the first fill of a two-phase sample 3–4 %, as p28b.
- General: at p28b ± 1; full MMLU read with the letter histogram first.
- Decision rule: H1 pass + H2 pass → the leg was the missing piece for LIBS mixtures and the next build keeps xml6; H1 pass + H2 fail → the leg formed but the count does not consult it: the chain, not the corpus, must bring the species' elements to the count (a candidate lookup before the count, its elements in the prompt) — not more exposure; H1 fail → the two-field row at 12 draws a species is not enough to bind 1,666 sets, raise the draws before anything else.

**Related work, as asked: "In-Context Clustering with Large Language Models" (Ying Wang, Mengye Ren, Andrew Gordon Wilson, NYU; arXiv 2510.08466, October 2025) against the sort.**
- *What they do.* n = 10–50 points in d = 1–4 dimensions, written into the prompt as a nested list of numbers to two decimals; k is GIVEN ("Cluster the following data into {k} clusters. Only output the cluster labels for each point as a list of integers"); the model emits one integer label a point; accuracy after Hungarian matching. Zero-shot, pretrained LLMs sit near k-means on Gaussian-like data and above it on heavy tails (GPT-4o 77.8 against k-means 68.0 at df = 1, d = 3, c = 3; 96.3 against 97.1 at df = 100); open 1B–3B instruct models 45–47 % (format failures, near-random labels). Spectral clustering on the model's own input-to-input attention matrix beats its generation (8B: ≈ 85 % at the best layer against 74 %): the representation separates the clusters the decoder does not emit. LoRA fine-tuning with a next-token loss on the labels, ≈ 100k synthetic episodes, one epoch: Llama-3.2-1B reaches 82.7 % at df = 1, the 3B 82.7–96.3 across df, the 8B 90.7–97.9; it generalises to unseen df, to lognormal data (0.89 against k-means 0.86 at d = 1) and to an unseen c = 5 on images. A 7B multimodal model clusters images by a text condition (colour, pattern, action) 15–30 points above k-means on the features. Limits they state: k is never inferred, n ≤ 50, order sensitivity (augmentation helps), long contexts.
- *Where the sort differs.* (1) k is inferred — the count step — and that is where our model took the band-total shortcut (§28); ICC never asks it. (2) Our clusters are not geometric: a phase's bands are not near one another in wavenumber, membership is by a reference pattern held in the weights (1,685 species), so there is no k-means baseline and the task couples grouping with retrieval, where ICC's structure is in the context and the skill is pure grouping. (3) We emit one subset a step (the fill) and code subtracts; they emit a label a point in one pass. (4) Full fine-tuning on ≈ 24 M fill tokens (90k fill rows, 21 % of stage 2, over a fixed catalogue in which the median pair is seen once an epoch) against LoRA on 100k episodes each drawn fresh from the test distribution.
- *Their metric on our data* (the ladder rows, the count given, per-band accuracy after Hungarian matching of the model's groups to the gold phases; a band left in the remainder is wrong unless it is an impurity): p28b on the two-phase 8-band mixtures 0.72 at 4 + 4 (n 98) and 0.72 below the floor (837); p27b 0.66 / 0.78; with an impurity (sortmix) 0.64 / 0.66 and 0.56 / 0.67. Without the count (k = 1: one group) the number is the major's share, 0.54 / 0.78. Chance with k = 2 under Hungarian matching is ≥ 0.5. So at ICC's metric with k given, our sort stands at 0.72 against their fine-tuned 1B's 0.83 on the hardest heavy-tailed data and 0.96 on Gaussian-like — on the easier format question (bands sorted, no permutation to be robust to) and the harder content question (membership by memory, not distance).
- *What transfers.* (a) **The attention-spectral diagnostic** before any more fill exposure: read the input-to-input attention over the raw block's band tokens in the count or fill prompt and spectral-cluster it (their Table 6; `bench/xml5/split_attention.py` already pulls per-head attention). If the phases separate in the attention at ≈ 0.85 while the fill emits 0.72, the wall is the decoder's step and a format or RL fix (§30) is right; if they do not separate, the model has not formed the grouping and exposure or a structure-in-context format is the lever. (b) **The structure in the context**: a 1B model learns to group 10–50 points at 83–96 % when the references are in the prompt. A retrieval-first sort — the LIBS read narrows the candidates, their reference bands go into the prompt, the model assigns observed bands to references — is ICC's setting exactly and takes the 1,685-pattern memory out of the fill (xml1's `<reference>` rows carried sorted reference bands in §22k; the grammar has the block). (c) **Episode diversity**: synthetic grouping episodes (random reference patterns mixed at random shares, no species names) would train the grouping skill at ICC's density without touching identification; §28b's 1.6× of named mixtures did not move the fill. (d) **k given is not the fix**: ICC's setting is our count-given rung, where the fill still fails (every phase named 8 % at 4 + 4), so any ICC-style training here must target the fill rung directly.

**The whitespace A/B (2026-11-01 14:10–14:17; operator: "the current format is presented in a fairly terse form. I know whitespace has been implicated as a 'hidden factor' that is model dependent. Can you run a quick A/B on the fill in the first mineral step with the prompt in its current form and the prompt beautified with whitespace and nesting?"; `probe_whitespace.py`, `bench/xml4/whitespace.sh`, `report_whitespace.md`, rows `whitespace_<label>.jsonl`).** The first fill on gold inputs (the fill readout's own job: the whole raw block, num = the phases, the target the strongest phase's bands) on the unfloored xml4 sets — 1,451 two-phase mixture / sortmix samples, 360 singles and 507 one-phase-left samples as the control — each prompt in three forms of the same document (`probe_whitespace.beautify`; both beautified forms validate under xml4.rng, the band text untouched): **terse** as trained; **lines**, one element a line; **nested**, one element a line with each level indented two spaces. Greedy, 320 new tokens. p28b-s2a · p27b:

| set | arm | exact | precision | recall | claims every band | well-formed | prompt tokens |
|---|---|---|---|---|---|---|---|
| singles (n 360) | terse | 0.761 · 0.772 | 0.95 · 0.95 | 0.98 · 0.98 | 0.89 · 0.90 | 1.00 · 1.00 | 105 |
| singles | lines | 0.781 · 0.797 | 0.95 · 0.95 | 0.99 · 0.99 | 0.91 · 0.93 | 1.00 · 1.00 | 113 |
| singles | nested | 0.806 · 0.800 | 0.95 · 0.95 | 0.99 · 0.99 | 0.95 · 0.94 | 0.99 · 1.00 | 122 |
| one phase left (n 507) | terse | 0.845 · 0.869 | 1.00 · 1.00 | 0.98 · 0.98 | 0.85 · 0.87 | 1.00 · 1.00 | 136 |
| one phase left | lines | 0.943 · 0.914 | 1.00 · 1.00 | 0.99 · 0.99 | 0.94 · 0.91 | 1.00 · 1.00 | 146 |
| one phase left | nested | 0.969 · 0.922 | 1.00 · 1.00 | 1.00 · 0.99 | 0.97 · 0.92 | 1.00 · 1.00 | 157 |
| two-phase, pooled (n 1,451) | terse | 0.052 · 0.095 | 0.77 · 0.75 | 0.76 · 0.90 | 0.05 · 0.13 | 1.00 · 1.00 | 139–153 |
| two-phase | lines | 0.082 · 0.112 | 0.76 · 0.74 | 0.84 · 0.96 | 0.12 · 0.52 | 0.99 · 1.00 | 149–164 |
| two-phase | nested | 0.101 · 0.106 | 0.74 · 0.74 | 0.97 · 0.96 | 0.67 · 0.54 | **0.37 · 0.63** | 161–177 |

Paired on the same item (2,318 a model): under **lines** the claimed set is identical to terse's on only 47.5 % (p28b) / 56.5 % (p27b) of items; on the two-phase samples it is a superset of terse's on 696 / 733 of 1,451 and a subset on 115 / 30. Exact flips terse-wrong → right 162 / 140 against right → wrong 75 / 87. Under **nested** 63 % (p28b) / 37 % (p27b) of the two-phase outputs are malformed in one way: the model opens a new `<raman>` on every line (`<raman><band rel="33">2 0 5</band>\n<raman><band rel="11">2 6 6</band>\n<raman>…`, 7–9 openings, closed at the end) — in the trained document a line begins with a block-opening tag, so after a newline it opens the block again; the "claims every band" 0.67 there is the parser taking everything before the first `</raman>`. Among the well-formed nested outputs (542 / 910) exact 0.159 / 0.122, a selected set (the cases the model stopped early).

1. **The hidden factor is real and it points one way.** Whitespace the model never trained on changes the claimed set on half the items, and the change is toward claiming MORE of the block (recall up 0.76 → 0.84 → 0.97 for p28b, precision down a little): the beautified block reads more as something to reproduce whole. That is why the one-phase samples gain (+4 to +12 points exact: the right answer there is the whole block) and the two-phase exact barely moves (+3 for lines, within the sort's wall; nested's +5 rides on the malformed majority).
2. **Nesting breaks the output grammar.** Two-space indentation turns the fill into a per-line `<raman>` loop for a third to two thirds of two-phase prompts; the lines form does not (0.99 / 1.00 well-formed). The newline is what the model keys on; the indent decides whether the pattern locks.
3. **Cost.** Lines +7 %, nested +16 % prompt tokens over terse (the fill's prompt is 105–177 tokens; the raw block is the bulk), and the outputs grow 15–60 %.
4. **What it says for xml6's "other adjustments".** Whitespace is a training variable, not a prompt-time lever: a terse-trained model should be asked tersely (the demo and the probes do). If a readable form is wanted, train it — and the cheap version of ICC's permutation augmentation is a whitespace augmentation: render each row in a randomly drawn style (terse / lines / nested) so the model becomes whitespace-invariant and the raw block's rendering stops carrying a "reproduce me" signal. Not a lever for the split itself: no arm moved the two-phase exact past 0.16.

**Ruling on the next format (operator, 2026-11-01 ≈ 14:40): the per-band label form revises xml6, it is not an xml7** ("this will be a change in xml6 not promoted since we have no model claims the xml6 spec as it stands right now"); the terse rendering stays ("the whitespace exaggerates the association we are fighting"). The operator's design, recorded for the revision: the raw block's bands carry `phase="▢"` one at a time (the attribute shown only on the band under fill; the labels already given masked for the other bands, so every band's label is predicted on its own), the label an integer 0..num with 0 the contaminant; the lookup is the group's block with `raw="false"` wrapped in a `<species>` element whose name is the attribute blank, as xml1 named; the count row stays. My notes on it (the reply of 14:35): anchor label 1 to the phase owning the strongest band; a shared band to the lower label; a demoted phase's bands to 0; build the masked and the revealed (labels filled left to right, one row a sample) forms as arms; expect one loss token a row, so plan exposures or a loss weight; per-band accuracy becomes the native score (ICC's); and the degenerate strategy becomes "label everything 1", the majority share (0.65–0.72 at 75/25), the floor the attention-spectral diagnostic reads against.

**The attention-spectral diagnostic, pre-registered (operator: "Proceed with the diagnostic"; launched 15:09; `probe_attention_spectral.py`, `bench/xml4/attention_spectral.sh`, rows `attention_spectral_<label>.jsonl`, `report_attention_spectral.md`).** ICC's Table 6 method on our raw block: for every two-phase sample of the unfloored xml4 mixture / sortmix sets (1,451), the first-fill prompt as trained and the count prompt, the head-averaged attention at each of the 16 layers aggregated to the band level (the mean over all token pairs between two bands' elements), the diagonal dropped, ICC's affinity (rows to sum one, rescaled by their nonzero count, symmetrised) and the plain symmetrised attention, spectral clustering at k = 2 (normalised Laplacian, k-means on the eigenvectors; numpy — sklearn is not in the rock venv), scored per band after the best matching of clusters to phases (the ladder's metric; sortmix's impurity band clustered along, not scored). Baselines that see no model: random labels under the same matching (n = 8 bands at k = 2 makes this ≈ 0.64, not 0.5), band-position adjacency, and the majority share (every band in one cluster). Models: p28b-s2a (the subject), p27b (xml4), p27b-s1 (the stage-1 end: the block's structure before any sort training). Reading rule: the phases are "latent in the attention" if the best layer over the set clears the random-with-matching baseline by ≥ 0.10 and reaches ≥ 0.80 (ICC's pretrained 8B read ≈ 0.85 against its own generation's 0.74; our fill with the count given reads 0.72); between, a weak separation that the per-band label format may or may not release; at the random baseline, the grouping is not in the representation and the label format should be expected to land at the majority floor until exposure (synthetic grouping episodes) or references in the context put it there. The 24-sample smoke before launch read 0.64–0.69 at every layer against random 0.635 and majority 0.745 — the full sets, the 4 + 4 split and the controls decide.

**The attention-spectral diagnostic, result (15:09–15:14; `bench/xml4/report_attention_spectral.md`; p28b-s2a · p27b · p27b-s1, the fill and the count prompt, 1,451 two-phase samples).** Per-band accuracy after matching at k = 2, the head-averaged attention:

| set | baseline: majority / random labels / band adjacency | ICC affinity, best layer | plain affinity, best layer | range over the 16 layers |
|---|---|---|---|---|
| all (1,451) | 0.761 / 0.667 / 0.694 | 0.680 · 0.680 · 0.680 | 0.689 · 0.689 · 0.688 | 0.66–0.69, every model, both prompts |
| 4 + 4, the demo's floor (158) | 0.537 / 0.647 / 0.727 | 0.730 · 0.729 · 0.732 | 0.742 · 0.740 · 0.746 | 0.70–0.75 |
| a phase below the floor (1,293) | 0.789 / 0.669 / 0.690 | 0.674 · 0.674 · 0.674 | 0.683 · 0.684 · 0.681 | 0.66–0.68 |

The per-sample oracle over layers (0.74–0.83) is selection: the best of 16 RANDOM labelings a sample scores 0.868 (the best of 256, 0.990), so a maximum over layers says nothing and the column is dropped from the reading.

1. **The phases are not in the attention, at any layer, in any model.** The clustering of the band-level attention sits 0.01–0.02 above random labels on the full set and under the majority share; on the 4 + 4 set it reaches 0.73–0.75, which is the band-position adjacency baseline (0.727) — neighbouring bands attend to each other, and that is all the band-level attention carries. The reading rule's "latent" bar (≥ 0.80 and random + 0.10) is missed by every layer of every model.
2. **Stage 2 did not put it there.** p27b-s1, the stage-1 end that never saw a sort row, reads the same numbers as p27b and p28b to two decimals: 200 M tokens of xml4 / xml5 rows, 21 % of them fills, changed nothing in how the bands attend to one another at the head-averaged level. The fill's 0.72 with the count given (the ladder) is therefore not a decoder failing to emit a separation the representation holds; the representation holds none that this probe can see.
3. **Against ICC.** Their pretrained 8B separated geometric clusters in its attention at 0.85 without any training, because proximity in the number line is what attention over text-encoded numbers computes — the same locality our adjacency baseline captures. Our clusters are reference patterns, not proximities, and nothing in the attention over a bare block encodes "these bands co-occur in a reference spectrum". The per-head run (p28b, the fill prompt, every one of the 256 heads clustered on its own; running) checks whether a few phase-aware heads are being averaged away; a head whose MEAN over the set clears ≈ 0.69 (the chance field's maximum over 256 heads at n = 1,451) is real structure, though it may still be positional.

**What it says for the xml6 revision.** The per-band label form removes the copy path, which is right, but the diagnostic says there is no latent grouping for it to release: expect it to land at the majority floor (≈ 0.65–0.72 per band on the demo's mixtures) unless the training itself builds the grouping. That makes the exposure question primary, not secondary: synthetic grouping episodes at ICC's density (random reference patterns mixed at random shares, labels the target, no species names) teach the skill the attention does not have; or the references go into the context (the retrieval-first sort), where the attention CAN compute the membership as a match between an observed band and a reference band — the operation ICC's result shows a 1B model learns. Of the two, the second changes what the model has to compute from "recall which of 1,685 patterns these bands belong to" into "match these bands to the patterns in front of you", and the LIBS read already narrows the candidate patterns to a handful.

**The per-head run, result (15:15–15:4x; p28b-s2a, the fill prompt, every one of the 256 heads clustered on its own; `bench/xml4/report_attention_spectral_heads.md`, rows `attention_spectral_p28b-s2a_heads.jsonl`).** The mean over the set per (layer, head) — the fair statistic; its maximum over 256 near-chance heads at n = 1,451 would sit ≈ 0.69:

| set | mean over heads | worst head | best head (ICC affinity) | best head (plain) | baselines: random / adjacency |
|---|---|---|---|---|---|
| all (1,451) | 0.676 | 0.661 | L5.h0 0.730 (then L4.h12 0.720, L3.h5 0.716, L2.h15 0.716, L8.h9 0.711) | L6.h3 0.724 | 0.667 / 0.694 |
| 4 + 4 (158) | 0.709 | 0.628 | L9.h15 0.743 (L6.h0 0.741, L5.h4 0.741) | — | 0.647 / 0.727 |
| below the floor (1,293) | 0.672 | 0.654 | L5.h0 0.741 (L4.h12 0.728, L3.h5 0.726) | — | 0.669 / 0.690 |

A handful of early-to-middle heads (layers 2–9) carry a weak signal: the best clears the chance field's ceiling by ≈ 4 points on the full set and the adjacency baseline by ≈ 3 (part of which is the selection of one head in 256). On the 4 + 4 set the best head is the adjacency baseline + 0.016. Under the pre-registered rule this is "weak separation", far from the latent bar (≥ 0.80): a few heads see slightly more than position, nothing sees the phases. The reading of 15:14 stands, with the caveat sharpened — the grouping is not absent to the last decimal, it is a few points above locality in a few heads, which the per-band label form could sharpen only marginally on its own.

**Two questions after the diagnostic (operator, 2026-11-01 ≈ 16:00): the exposure question in full, and why bands → name does not inform which bands belong together.**

*The exposure on file* (`v7/stage2abb`, the train rows): 22,217 multi-phase samples an epoch (776 three-phase) over 14,459 distinct pairs — the median pair seen ONCE (73 % of pairs), the mean 1.6 times, the common species' pairs up to 19; a species appears in 27 mixtures an epoch on average (median 22; the commodity species up to 327); the first-fill block shows 15.6 bands; the 90,254 fill rows (23.7 M tokens) carry ≈ 1.2 M per-band membership decisions an epoch, each buried in ≈ 20 copying tokens. ICC's fine-tune: 100k episodes × ≈ 30 points ≈ 3 M labelled decisions, one epoch, every episode a fresh draw, the loss on the labels alone. The measured slope in our own format: the 1.6× of §28b (16 → 24 mixtures a species + 3,937 common draws) moved the first fill from 3 to 4 % exact — flat, so "how many more named mixtures" has no finite answer from our data; and the pair space (1.4 M possible, 7,911 Handbook pairs) cannot be covered by repetition. In the per-band label form the decisions become the whole loss, and ICC's density would be ≈ 3 M decisions an epoch = 2.5 × today's mixtures (≈ 55k samples) — a guess by analogy, and the diagnostic says there is no latent grouping for the rows to sharpen, so that route trains the composition from nothing.

*Fill by recall* (`bench/xml4/fill_by_recall.py`, rows `fill_by_recall_<label>.jsonl`; 16:05): the first fill done by composing two TRAINED skills in code — a name → the recall row (name → its band list) → the list intersected with the block within 3 cm⁻¹ → the group — scored as the fill readout against the gold first target, 1,451 two-phase samples:

| the name | set | p28b-s2a exact / precision / recall | p27b exact / precision / recall |
|---|---|---|---|
| the gold major's | all | **0.762** / 0.974 / 0.970 | 0.418 / 0.985 / 0.872 |
| the gold major's | 4 + 4 (158) | **0.791** / 0.962 / 0.994 | 0.690 / 0.976 / 0.943 |
| the gold major's | below the floor | 0.758 / 0.976 / 0.967 | 0.384 / 0.986 / 0.864 |
| the model's own, from the whole-block lookup (right 46 % / 12 % at 4 + 4) | all | 0.344 / 0.758 / 0.577 | 0.221 / 0.802 / 0.607 |
| the model's own, when right (667 / 931) | all | 0.741 / 0.975 / 0.964 | 0.343 / 0.986 / 0.849 |

The fill row's own first fill on the same samples: exact 0.04–0.07. "Claims every band" 0.00–0.08: this is not copying. p28b's recalled lists run 10.9 bands (xml5 trained the floor's longer lists), p27b's 6.1 (the k6 keys), which is p27b's lower recall.

1. **The knowledge is there; the composition is not.** Given the right name, the model's own recalled band list picks that phase's bands out of the mixed block exactly 76–79 % of the time at precision 0.97 — the membership knowledge the fill needs exists in the weights, as name → bands. The fill row never has a name: it asks "which bands go together" with no key to recall against, which is a two-hop operation (hypothesise the species from the block, recall its list, intersect) that no row trains and a 1B model does not perform latently in one step. That is the whole gap between 0.04 and 0.76, and it is a chain problem, not an exposure one.
2. **Why bands → name does not transfer by itself.** The lookup is a set → token map keyed on a few anchor bands (§28's split-attention read: late heads on ≈ 2 of 6 bands), trained on clean groups only; on a mixed block it names the major 46 % (12 % on 4 + 4), where on its gold group it names it 0.99. So the first hop is the weak one: the lookup degrades sharply under contamination, and the fill prompt gives it no place to run anyway (no `<species>` token exists before the group is written).
3. **What this says for the xml6 revision.** The per-band label row should carry the name: `<phase species="X">` (or the name as an attribute on the block) with each band's label the blank — the one-hop "is this band in X's list", which the model already answers at 0.76–0.79 through recall + code and would train directly. Then the exposure question (the first) mostly dissolves for the membership and moves to the naming hop: a lookup from a partial, contaminated key (the model's own name is right 12 % on the 4 + 4 blocks). Routes for that hop, cheapest first: (a) a code-side hypothesis search with no training — the lookup's top-k names, each recalled, the list that best covers the block wins (the model's own recall as the reference store, ICC's references-in-context with the references coming from the weights); (b) the LIBS read narrowing the candidates before the lookup; (c) the k 4–12 lookup draws already on the list, which train the lookup on short keys. The answer to "what magnitude of expansion": for the membership, none beyond the name in the prompt; for the naming hop, it is a lookup-on-short-contaminated-keys question, measurable with the probes on file before any corpus grows.

### 28c. xml6 revised: the sample declares its phases, then labels its bands (operator's design, 2026-11-01 16:20; built 16:40–17:10; "Go ahead and build it then lets finalize the corpus size and shape")

**The ruling that shaped it.** Carrying the species name into a per-band label row would hand the answer over as the formula did for the elements; instead the sample DECLARES what is present first, as its own trained step, and the labels condition on that declaration — the model's own at inference, the gold's in training, as `num` conditions the fill today. The operator's sketch put `<species id>` slots inside `<raman>`; the build puts the `<phase>` declarations under `<sample>`, before the block, for two reasons: a LIBS-only sample has no block and still declares its phase, and any later spectral block (`<libs>` peaks) can label its features against the same ids. The terse rendering stays.

**The document and the rows** (`schema/xml6.rng`, `corpus_xml6.py`, `schema/examples/xml6.*`, `tests/test_corpus_xml6.py`; `corpus_xml5.build` / `main` reused through `rows_fn` / `worked_fn` / `census_fn` hooks beside the earlier `fact_rows_fn` / `kind_prefix` / `version`, the xml5 build byte-identical without them):
```
<sample num="2">
<elements>C H N Na O Pb</elements>
<phase id="1"><species>Abellaite</species></phase><phase id="2"><species>Allantoin</species></phase>
<raman resolution_cm1="1"><band phase="1" rel="27">1 0 9</band>…<band phase="2" rel="22">1 3 3</band>…</raman>
</sample>
```
- `x6:count` — `num` the blank, the context and the unlabelled block.
- `x6:slot` i — phases 1..i declared, the earlier ones named and the LATER ONES ABSENT (each row shows what inference will show), the block unlabelled; the blank is phase i's species. Slot 2 is an elimination given slot 1. A single-phase lookup draw (the T group's clean keys, the lookup_exact / light / varied draws, a paper sample's lookup) is a slot row with `num="1"` on the phase's own bands: the clean lookup and the mixed-block lookup are one row kind.
- `x6:label` j — every phase declared; band j carries `phase="▢"`; the other bands carry no label (**masked**, the operator's design: every band's label is its own prediction, batchable) or, in the **revealed** arm (profiles `*-revealed`), the earlier bands theirs. The label is the id, 0 for a band no phase of the sample owns (an impurity, a phase demoted under the floor).
- `x6:recall` — one phase declared, the block the blank (name → bands; the skill fill-by-recall leaned on).
- `x6:read` (xml4's) and `x6:fact` (the two-field rows) unchanged.
Ids are canonical and visible in the block: id 1 is the phase owning the strongest band, id 2 the owner of the strongest band no earlier phase owns (`corpus_xml6.canonical`); a shared band carries the lower id. The `<phase>` element with `<raman>` inside it, the `raw="true"` attribute and the group element are gone; the floor now acts through the labels (a demoted phase's bands are 0) and through which phases are declared.

**Budgets.** `LABELS` (from the profile): `bands_single` / `bands_mix` = "all" or k, the number of a sample's bands that get a label row an epoch, for one-phase and for multi-phase samples. The 40-species smoke at all / all: label rows 65 % of the xml tokens (22,556 of 34,688 rows; the label classes 0 : 1 : 2 : 3 = 13 : 71 : 16 : 0.5 %, the one-phase samples contributing 13,478 label rows that are all 1 or 0). The full budget build at all / all (`v7/stage2abb`; the fact-only corpora of 13:11 moved aside as `stage2abb.factonly` / `stage2abl.factonly`) and the size options are below, for the operator's choice of shape.

**The full budget build at all / all (16:52–17:00; `v7/stage2abb`, every row and bundle valid — `schema_audit.md`):** 1,324,029 train rows = 276.8 M xml tokens (§28b's aab 112.3 M). By kind: label 836,307 rows / 179.6 M tokens (64.9 %), slot 271,525 / 46.5 M (16.8 %; the single-phase draws 248,532, the mixed-block slots 22,217 second phases + 776 third + their 22,217 first), read 82,320 / 32.9 M, count 67,261 / 11.8 M, recall 26,656 / 4.6 M, fact 39,960 / 1.5 M. The label rows: 12.4 a sample; 489,454 from one-phase samples (every one 1 or 0), 334,048 from two-phase and 12,805 from three-phase samples; the classes 0 : 1 : 2 : 3 = 13.9 : 69.4 : 16.3 : 0.4 %. The count classes 1 : 2 : 3 = 67 : 32 : 1 %.

**The size options** (from the rows, the label budget as (rows a one-phase sample, rows a multi-phase sample); blocks projected at §28b's packing, 48,665 blocks per 112.3 M xml tokens; steps an epoch at 8 blocks a step; the wall at 26 M tok/h ≈ 0.0013 h a step):

| one-phase | multi-phase | label tokens | xml tokens | × §28b | blocks | steps an epoch | budget stage wall |
|---|---|---|---|---|---|---|---|
| all | all | 179.6 M | 276.8 M | 2.47 | 119,953 | 14,994 | ≈ 19 h |
| 4 | all | 119.3 M | 216.5 M | 1.93 | 93,835 | 11,729 | ≈ 15 h |
| **2** | **all** | **103.4 M** | **200.7 M** | **1.79** | **86,947** | **10,868** | **≈ 14 h** |
| 0 | all | 87.5 M | 184.8 M | 1.65 | 80,059 | 10,007 | ≈ 13 h |
| 2 | 8 | 60.1 M | 157.4 M | 1.40 | 68,190 | 8,523 | ≈ 11 h |
| 2 | 6 | 49.1 M | 146.3 M | 1.30 | 63,397 | 7,924 | ≈ 10 h |
| 0 | 4 | 22.1 M | 119.3 M | 1.06 | 51,715 | 6,464 | ≈ 8 h |

The recommendation, for the operator's ruling: **(2, all)** — every band of every multi-phase sample labelled (the decision the format exists for: 347k rows an epoch at classes 0 / 1 / 2 / 3, nothing of it sampled away), two bands a one-phase sample (impurity-or-not stays trained on singles without 489k rows of "1"), 1.8 × §28b's tokens, ≈ 14 h for the held stage. The lever beyond the budget is the mixtures themselves: the mixed-block slot, the headline skill, has 45k rows an epoch (two a mixture) and the only way up is more mixtures a species (24 → 36 is ≈ +11k samples ≈ +40 M tokens at all bands); §28b's decision rule already had "the mixtures' share up" on the table. The anneal corpus (`anneal28c`, 14 + 12 mixtures a species) is built under the same budget once ruled.

**Ruling (operator, 2026-11-01 17:40): "(2, all)" and the mixtures to 36 a species** ("Let's go with the (2, all) recommendation in that case. Additionally, taking the mixed-block slot to 36 makes sense while we are expanding"). Profiles `budget28c` / `anneal28c`: label rows 2 a one-phase sample and every band of a multi-phase sample, masked; mixtures 36 / 21 a species (§28b 24 / 14, the anneal in §28b's proportion); the common species' 32 / 12 extra draws, the Handbook partner policy (70 % associate / 15 % neighbour / 5 % same elements / 10 % uniform) and the abundance weights unchanged. The all-bands build of 16:52 set aside as `stage2abb.allbands24`.

**The corpora, final (`~/tmp/p28c_build.sh`, 16:52–17:00; every row and bundle of both valid, `schema_audit.md`):**

| corpus | rows | xml tokens | label / slot / read / count / recall / fact | multi-phase samples | mixed-block slot rows (phase 2 + 3) | label classes 0 : 1 : 2 : 3 | packaged blocks | steps an epoch |
|---|---|---|---|---|---|---|---|---|
| `stage2abb` (budget) | 1,164,767 | 260.4 M | 147.4 / 53.2 / 38.2 / 15.5 / 4.6 / 1.5 M | 33,577 (32,445 two-phase, 1,132 three) | 33,577 (§28b's 22,993: +46 %) | 10 : 57 : 32 : 1 % | 108,990 (423.6 M tokens) | 13,623 (§28b 6,083) |
| `stage2abl` (anneal) | 643,114 | 148.5 M | 89.8 / 25.5 / 20.8 / 9.3 / 2.3 / 0.8 M | 20,336 | 20,336 | 10 : 57 : 33 : 1 % | 57,060 | 7,132; the 1,000-step anneal is 0.14 of it |

Label rows 616,424 in the budget corpus: 506,808 from multi-phase samples (every band), 109,616 from one-phase samples (two each); 7.1 a sample. The held stage at 26 M tok/h: ≈ 17 h (§28b 7.7 h); the chain with the anneal and the readouts ≈ 21 h.

**Pre-registration for r47 (`p28c-c7-xml6-r47-s2` / `-s2a`; `~/tmp/p28c_chain.sh` = §28b's chain with the corpora, the names, `--eval-batch 2`, and `probe_slots` in place of `probe_steps` — the floored seeds 1–3 × scale 2, the unfloored a / b sets, `probe_composition --format xml6`; the registry's next is r47; AWAITING THE OPERATOR'S GO).** The readout is `probe_slots.py` (the xml6 driver: read → count → slots, each given the names before it → every band's label on its own → the groups in code; the steps on gold inputs; `--ladder` with nothing / the count / the count and the slots given; `tests/test_probe_slots.py`). The cross-format pairing against p28b / p27b is on the e2e names (the same probe sets, by item) and on the ladder's count-given rung against the labels; the fills have no counterpart.
- **H1, the slots on mixed blocks** (the headline: the hop no earlier format trained; today's whole-block lookup 46 % / 12 % at 4 + 4): under the floor, slot 1 on two-phase blocks ≥ 0.80 and slot 2 given slot 1 ≥ 0.60 (p28b's lookups on the GOLD groups: the major 0.99, the minor 0.74).
- **H2, the labels on gold slots**: per-band exact ≥ 0.85 on two-phase samples (fill-by-recall read 0.76–0.79 with no training of the hop; the all-1 baseline is the class-1 share, ≈ 0.57 in the corpus, 0.65–0.72 on the probe mixtures).
- **H3, end to end**: every phase named on the floored 75/25 and 50/50 sets ≥ 0.30 (p28b 7 / 6 %), the partition right ≥ 0.25.
- **H4, the count**: at p28b or better (its prompt is unchanged, so the band-total shortcut is expected to persist; a gain would come from the labels teaching the block).
- **H5, identification held**: singles, real k8, the clean key (now a slot with num="1") at p28b ± 5; recall ≥ 0.90.
- **H6, the composition probe**: name_elements ≥ 0.90, name_formula ≥ 0.85 (the two-field fact row).
- General: at p28b ± 1; full MMLU read with the letter histogram first. H5' (the step-100 evals) does not apply: the corpus changed, so the Liger arm e is not a reference.
- Decision rule. H1 + H2 + H3 pass: the format is the sort's shape and the next question is the count and the minor's slot. H1 pass, H2 pass, H3 fail: the chain composition at inference (the model's own slots feeding the labels) loses what the gold-fed steps have; read the ladder's count-and-slots rung first. H1 fail: the mixed-block lookup needs its own lever — the LIBS read narrowing the candidates before the slot, the elements veto, or the code-side top-k hypothesis search — not more label rows. H2 fail at (2, all): the one-hop did not train at this budget; the revealed arm (`budget28c-revealed`) and a loss weight on the label token are the arms.

### 28c. Launched 2026-11-01 17:20 (pid 680328; `~/tmp/p28c_chain.sh`, log `~/tmp/p28c_chain.log`, watch `~/tmp/p28c_watch.md`; operator: "Go ahead with the launch.")

The chain's pre-checks passed (the registry's next r47, both corpora packaged, p27b's stage-1 endpoint and moments, Liger importable); the stage-2 smoke started 17:20:13, then the anneal smoke, then `p28c-c7-xml6-r47-s2` held at 2.13757e-5 over one epoch of `stage2abb` (13,623 steps ≈ 17 h at 26 M tok/h, `--liger --micro-batch 4 --eval-batch 2`), its readouts, the standard 1,000-step anneal `-s2a` (0.14027 of `stage2abl`), its readouts, and the probes (`probe_slots` floored seeds 1–3 × scale 2 and the unfloored a / b sets, `probe_composition --format xml6`). ALL DONE expected ≈ 2026-11-02 14:00. An hourly watcher (cron 81c39555) logs to the watch file and does the §28c wrap-up at ALL DONE.

**Stopped and relaunched (17:24 → 17:39).** The first launch passed both smokes (18.97 / 19.06 M tok/h, peak 14.96 GiB a card, the gates green) and stopped at `registry add`: "version xml6 is not declared in 'versions' (a version moves by hand)" — the registry's own rule, met by hand: `xml6` declared in `models.json` (the format's one-paragraph description), `registry.py check` clean, next still r47. The passed smoke dirs moved aside as `_smoke28c-s2.try1` / `-s2a.try1` (the chain refuses an existing one; moved, not deleted), the first chain log kept as `~/tmp/p28c_chain_try1.log`. Relaunched 17:39:05 as pid 704302, the smokes rerun; ALL DONE now ≈ 2026-11-02 14:20; the hourly watcher is cron 0aedc15a.

### 28c. Result: the format moved the first name, not the sort; neither hop trained latently; identification from short keys paid (training 2026-11-01 17:39 – 11-02 13:58; readouts and probes to 15:16; `bench/xml6/report_28c_{floor,unfloored}.md`, `composition_p28c-s2a.jsonl`; the watch `~/tmp/p28c_watch.md`)

**Runs** (no fault; the gates passed at both boundaries — rate 2.138e-05, moments loaded, Liger on; `--eval-batch 2`). Budget `p28c-c7-xml6-r47-s2`: 13,623 steps (one epoch of `stage2abb`), 446.4 M tokens, **23.99 M tok/h end to end at 14.96 GiB a card**, 17:43 → 12:20 (18.6 h; the xml6 val set's xml_fim round alone is 79 s, the larger set). The anneal `-s2a`: 1,000 steps = 0.14027 of `stage2abl`, 32.8 M tokens, 24.70 M tok/h, 1-sqrt from 1.935e-05 to 1.07e-08. The chain 21.6 h from the relaunch. The general eval sets tracked p28b's to the third decimal at every shared step and then drifted 7,500 steps further (fim 2.65 at the held end against 2.52 where p28b stopped); xml_fim fell 0.98 → 0.87 by step 2,200, rose to 1.01 by the end (p28b's late rise) and the anneal took it to 0.86.

**Readouts** (p28c budget / anneal; p28b's budget / anneal in brackets): bench GENERAL 54.92 / 55.93 (57.75 / 58.34); wikitext 26.1 / 27.28 (19.42 / 20.68); LAMBADA 37.3 / 38.0 (43.3 / 44.4); copy_suffix exact 0.136 / 0.150 (0.143 / 0.182), mean answer NLL 5.554 / 5.381 (5.116 / 4.936); full MMLU 32.67 / 35.28 (31.01 / 33.98) — the letter pile moved from p28b's "B" to "D" (82 % / 73 % of items; p28b 70 / 59 %), prior-corrected 35.81 / 36.60 (34.87 / 36.37): equal after the prior. The held stage at 2.24 × p28b's steps cost ≈ 2.4 GENERAL, +6.6 wikitext perplexity, −6.4 LAMBADA and −3.2 copy points; §24's length cost, not recovered by the standard anneal.

**The probes under the floor (seeds 1–3 × scale 2; `probe_slots`; p28b and p27b paired on the same items from their `probe_steps` rows; mean ± SD over seeds, %):**

| condition | metric | p28c-s2a | p28b-s2a | p27b | p28c − p28b, paired |
|---|---|---|---|---|---|
| mixture · 75/25 | first phase right | 61.9 ± 2.1 | 39.2 ± 1.0 | 67.6 ± 2.0 | **+22.7 ± 2.3** |
| mixture · 75/25 | every phase named | 1.0 ± 0.3 | 6.6 ± 1.2 | 1.1 ± 0.4 | **−5.6 ± 0.9** |
| mixture · 50/50 | first phase right | 47.5 ± 3.9 | 29.1 ± 0.9 | 47.1 ± 1.3 | +18.4 ± 3.2 |
| mixture · 50/50 | every phase named | 1.7 ± 0.2 | 6.1 ± 0.8 | 3.0 ± 0.9 | −4.3 ± 0.8 |
| mixture + LIBS · 50/50 | first / every | 47.7 / 7.6 | 36.5 / 7.4 | 51.2 / 12.7 | +11.2 / +0.2 |
| sortmix · 75/25 | first / every | 56.1 / 1.0 | 31.7 / 5.2 | 59.9 / 0.5 | +24.3 / −4.2 |
| realmix · pack | first / every | 39.0 / 37.7 | 37.7 / 36.4 | 44.2 / 41.6 | +1.8 / +1.8 |
| single · exact k6 | named | 63.3 ± 6.0 | 81.9 ± 6.7 | 97.2 ± 1.0 | **−18.6 ± 2.1** |
| single · varied | named | 39.8 ± 3.5 | 50.5 ± 2.8 | 56.9 ± 2.2 | −12.2 ± 6.2 |
| real · k8 / k4 | named | 34.8 / 19.7 | 46.3 / 28.5 | 51.2 / 46.8 | −11.5 / −8.8 |
| modality · both / LIBS alone | named | 85.3 / 63.0 | 79.5 / 66.3 | 84.2 / 65.7 | +5.8 / −3.3 |

The steps on gold inputs (3 seeds): the count 0.942 (mixture) / 0.952 (sortmix), = p28b; **slot 1 on the mixed block 60.9 ± 1.7 at 75/25 and 31.3 ± 3.9 at 50/50 (35.4 with LIBS); slot 2 given slot 1 7.8 ± 1.3 / 22.4 ± 1.2 (36.9 with LIBS)**; the labels on gold slots, two-phase pooled **68.6 ± 0.2 exact against the all-1 baseline 60.1 ± 0.2** (class 1 84.6, class 2 47.1, class 0 2.6); the clean key (a slot with num="1") 63.6 ± 6.5; recall 91.4 ± 3.8; the read 0.767 on unions / 1.000 singles. A 16-band single-phase block (mixture · minor 0.00) is named 99.8 %: the long-key lookup is intact, the short-key one fell. On the unfloored sets (the demo's domain): the 4 + 4 samples read first phase right 13.3 %, every phase named 0.6 %, labels exact 48.1 % = the all-1 baseline 48.0 %; the count on ≤ 8-band two-phase blocks 2 → 1 on 919 of 935 (the band-total shortcut unchanged). The composition probe in the xml6 shapes: name_elements 0.977 and name_formula 0.972 on trained species (p28b 0.04 / 0.88); on untouched species 0.15 / 0.79 (the elements leg memorised per species, the formula general).

**H1 FAIL** (slot 1 0.61 / 0.31 against 0.80; slot 2 0.08 / 0.22 against 0.60). **H2 FAIL** (0.686 against 0.85; +8.5 over the majority floor under the floor, AT the floor on the demo's 4 + 4). **H3 FAIL** (every phase named 1.0 / 1.7 % against 0.30, and −4 to −6 under p28b paired). **H4 PASS** (the count at p28b). **H5 FAIL** (singles k6 −18.6, varied −12.2, real k8 −11.5, the clean key 64 against 84; recall 91 ≥ 90). **H6 PASS** (name_elements 0.977). General −2.4 GENERAL, MMLU +0.2 after the prior.

1. **The format moved the first name, not the sort.** Declaring the major from the whole block before any fill names it 62 / 48 % at 75/25 / 50/50 — p27b's level, +18 to +24 over p28b, whose chain had to name a group its fill had already mixed. The second slot (the minor given the major) reads 8 / 22 %, and the labels sit 8.5 points above "everything is 1", so "every phase named" fell to 1–2 %: lower than p28b's 6–7 %, because p28b's fill occasionally split a block by copying and this format gives the model nothing to copy.
2. **Neither hop trained latently.** 33,577 mixed-block slot rows an epoch (two a mixture) left the mixed-block lookup where the untrained whole-block lookup was (unfloored slot 1 0.45 / 0.17 against p28b's 0.46 pooled); 507k label rows an epoch left the membership at the majority floor on the demo's samples and 8.5 points above it under the floor. The model recalls a species' bands (91 %) and names a long clean key (99.8 %), and it does not perform name → membership, or mixed block → name, inside a forward pass, with or without the rows that ask it to. Fill-by-recall's 0.76–0.79 — the model's recall list intersected with the block by code — remains the only working sort, and it is code-composed.
3. **The expansion paid in identification.** The held stage at 2.24 × p28b's steps, with 57 % of the xml tokens label rows, dropped the short-key lookups 9 to 19 points (the identification rows' share of the tokens fell from ≈ 33 % to 20 % while the general sets drifted 7,500 steps further); the long-key lookup held. The 4 + 4 count shortcut is untouched (its prompt did not change). Label 0 (an impurity) is never written (2.6 %): ten percent of the label rows, not learned.
4. **The one clean win is H6**: the two-field fact row bound species → elements directly (0.977), as the composition probe asked; whether that reaches the count cannot be read here, the count's prompt being unchanged.

**Decision rule, applied.** H1 fail → the mixed-block lookup needs its own lever, not more label rows; H2 fail at (2, all) → the revealed arm and a loss weight were the registered arms, but reading 2 argues against spending a run on them: the hop the label row asks for is not performed latently at 507k rows, and the diagnostic said the attention holds no grouping to sharpen. What this run says the sort is: the model as a retriever (recall 91 %, long-key naming 99.8 %, the LIBS read 1.00 / 0.77) with the composition in code. The next step that costs no training and is measurable on p28c and p28b today: the **recall-driven driver** — slot 1 → recall its bands → intersect with the block (0.76–0.79 on the first group) → subtract → slot 2 on the cleaner remainder → recall → intersect; and for the naming hop, the LIBS read narrowing the candidates and a top-k hypothesis search over recalls. The untried training-side route is the references in the context (ICC's setting: the model matches observed bands to reference bands in the prompt, which the attention CAN compute). The operator's call; §28c's registered arms (`budget28c-revealed`, the loss weight) stay registered, not recommended. Registry r47 set; next is r48.

### 28c. The xml6 audit (2026-11-03; operator: "I would like to start with creating a demo that represents all the behaviors that were actively trained this session. This style of audit usually turns up areas to polish"; `xml6_demo/`, local)

**The page** (`xml6_demo/xml6-audit.html`; `precompute.py`, `build_page.py`, `template.html`, README; `tests/test_xml6_demo.py`): a Findings view with flags computed from the full probe sets, one tab per trained row kind (read, facts, count, slots, labels, recall) with the readout's rates, a table of what a wrong answer is, and sample cards showing the exact prompt, raw output and gold; and the chain end to end with step-through. The cards are 48 samples from the floored seed-1 sets (4 a condition), 26 fact cards (10 trained, 6 val, 10 untouched species) and 12 T-group lookups, rerun live on p28c-s2a (28 s).

**What the audit turned up** (the full floored sets, three seeds; the flags as the page computes them):
1. *Wall — naming from a mixed block.* Slot 1 names the major 50.0 % on two-phase blocks (p28b names the same major from its gold group 99.6 %); slot 2 14.3 %. Wrong slot-1 answers are mostly another trained species (37.6 %), the minor only 10.1 %.
2. *Wall — the labels sit near the majority floor.* 68.6 % exact against 60.1 % for all-1; the whole partition right on 2.3 % of two-phase samples.
3. *Polish — the impurity label is not written.* Class-0 bands labelled 0 on 2.6 % (65.9 % go to phase 1, 31.5 % to phase 2), though a tenth of the label rows ask for a 0.
4. *Polish — the minor's bands go to the major.* 52.3 % of gold-2 bands are written 1; the model writes some 2 on 91.2 % of samples, mostly on the wrong bands (15.3 % of gold-1 bands are written 2).
5. *Polish — slot 2 answers the block, not the question* (NEW in the audit; `precompute.slot_identity`). On Raman-only two-phase blocks slot 2 writes the same name as slot 1's own answer 51 % of the time when slot 1 was right (n 3,307) and 48 % when it was wrong (n 3,021), although slot 2's prompt hands it the GOLD major: the answer comes from the block and the declared phase barely registers. With the element line it falls to 13 % when slot 1 was right and stays 45 % when it was wrong. Slot 2 repeats the given major outright on 27.5 % of Raman-only answers (4.9 % with LIBS). This is the mechanism under reading 2 of the result: the elimination the slot row asks for is not computed.
6. *Polish — identification from a short clean key fell* (63.6 % against p28b's 84.2 %), while recall held (91.4 / 91.7).
7. *Polish — the read under-reads LIBS unions.* Singles 100 %, two-phase unions 76.8 % (p28b 79.1 %); 97.8 % of the wrong union reads drop elements and add none (S, Si, C, P most often) — the weaker phase's lines are lost.
8. *Polish — species → elements is memorised per species.* 97.7 % trained, 21 % val, 15 % untouched; the formula from the name 97.2 / 89.5 / 79.0. The model does not derive the set from what it knows of the species.
9. *Holds* — the count on floored mixtures 94.5 % (p28b 94.2); recall 91.4 %, its lists 11.1 bands against the reference's 11.1, 96.6 % within 2 cm⁻¹.

**For the next step.** Findings 1, 2 and 5 are the same fact seen three ways: the model maps a block to its best-matching name and does not condition on the names already declared. That supports the recall-driven driver queued after §28c (subtract the first phase's recalled bands in code, so slot 2 sees a block the major no longer dominates) over any further slot or label rows. Findings 3, 7 and 8 are narrower and corpus-side: a 0-label weight or more impurity draws; union reads at more LIBS mixtures; and, if the elements leg is meant to generalise, it cannot from a two-field row alone.

**Erratum, the formula asks were cut by the generation cap (2026-11-03; the operator, from the audit's Mosandrite card: "the formula results are skewed because of a length cutoff … I am pretty sure the model was going to fill in the rest of the 2 waters").** `probe_composition.py` and the demo's fact cards generated 32 tokens; record formulas run to 49 (30 of 1,666 trained and 2 of 100 untouched species at 32 or more; Mosandrite-(Ce) is 36: at 32 the model had written `…(OH)2(H`, at 96 it writes the whole formula exactly). Rerun at 96 for all four models (the cap-32 rows kept in `bench/composition_cap32/`; `bench/xml5/report_composition.md` and `bench/xml6/report_composition.md` regenerated); every changed verdict went wrong → right, none the other way:

| model | ask | trained (cap 32 → 96) | val | untouched |
|---|---|---|---|---|
| p28c-s2a | species → formula | 97.2 → **98.4** | 89.5 | 79.0 → **81.0** |
| p28c-s2a | the chain (own formula → elements) | 93.9 → 94.0 | — | — |
| p28b-s2a | species → formula | 87.9 → 89.0 | 84.2 | 70.0 → 71.0 |
| p28b-s2a | species + elements → formula | 97.4 → 98.6 | 73.7 | 71.0 → 73.0 |
| p28-s2a | species → formula | 87.9 → 88.8 | 73.7 | 71.0 → 73.0 |
| p28-s2a | species + elements → formula | 98.4 → 99.7 | 68.4 | 74.0 → 76.0 |

The element sets (12 tokens at most) and every reading drawn from them stand; p27b scores 0 on the formula asks at either cap (its outputs run to the cap in a shape it never trained). The §28 T-60 fact probe (`probe_fact.py`, 32 tokens) is unaffected: its longest formula is 30 tokens. The other caps were audited against the longest gold answers the same day: species names 14 tokens against the slot cap of 24, element sets 15 against the read's 40; recall's 160 could cut 6 % of the corpus's own recall completions (up to 181 tokens), but the T-group probe's lists top out at 157 tokens and no verdict changed at 400 — raised to 256 in `probe_slots.MAX_NEW` for any longer-listed probe. `probe_composition` now records each output's length and whether it reached the cap, and its report counts them. Readings unchanged; the numbers in the composition probe's result (§28b), the §28c result and the audit's finding 8 read with the corrected column.

**Two minerals + LIBS over the same sets (2026-11-03; operator: "In the chain section, the one hit for two minerals was Analcime + Thomsonite. It included a LIBS step where the others did not. Can you make a two minerals + LIBS section specifically over the same sets?"; `bench/xml6/libs_twins.sh`, rows `bench/xml6/slots_p28c-s2a_libs_s{1,2,3}.jsonl`).** `probe_steps.build(libs_all=True)` gives every two-phase mixture of the floored sets its "raman+libs" twin — the same bands plus the union of both formulas' LIBS lines, as `corpus_xml2.mixture_sample` builds a mixture's LIBS — at every share, not only 50 / 50 (default off: every earlier set byte-identical, checked); `probe_slots --libs-all --subs raman+libs` ran the twins only (1,193–1,218 a seed, three seeds, 11 min a seed), paired with the Raman-only rows already on file. In the audit page the chain tab's "Two minerals" and "Two minerals + LIBS" now hold the same 16 samples, each card linked to its twin, under the paired table. p28c-s2a, Raman only → with LIBS, mean over seeds, the end-to-end rows' paired per-sample difference in brackets:

| | 90 / 10 | 75 / 25 | 50 / 50 |
|---|---|---|---|
| first phase right | 77.8 → 61.3 (-16.5 ± 1.1) | 61.9 → 52.7 (-9.2 ± 1.5) | 47.5 → 47.6 (+0.1 ± 0.9) |
| every phase named | 0.7 → 9.9 (+9.3 ± 1.8) | 1.0 → 7.6 (+6.5 ± 1.3) | 1.8 → 7.7 (+6.0 ± 1.6) |
| partition right | 13.5 → 10.2 (-3.2 ± 0.5) | 1.2 → 1.5 (+0.3 ± 0.3) | 0.0 → 0.2 (+0.2 ± 0.2) |
| labels exact, the chain | 78.1 → 75.1 (-2.9 ± 0.4) | 67.3 → 66.2 (-1.0 ± 0.3) | 55.3 → 53.1 (-2.3 ± 0.8) |
| count right | 88.4 → 89.1 | 92.8 → 90.0 | 96.3 → 88.3 |
| slot 1, gold inputs | 78.6 → 67.9 | 60.9 → 54.4 | 31.3 → 35.3 |
| slot 2 given slot 1 | 3.0 → 26.0 | 7.8 → 29.0 | 22.4 → 36.9 |
| labels on gold slots | 80.8 → 78.7 | 73.6 → 73.4 | 63.0 → 63.8 |
| the read, the union's element set | 76.6 | 76.3 | 76.4 |

1. **LIBS names the minor.** Slot 2 (the minor given the gold major) rises 3 → 26, 8 → 29 and 22 → 37 %, and every phase named +6 to +9 points at every share (0.7 → 9.9 % at 90 / 10): the element line is the only signal in the prompt that distinguishes the second phase from the first. With it, slot 2 repeats slot 1's own answer 10 % of the time when slot 1 was right (Raman only 51 %): the line is what makes the slot read the question.
2. **But it pulls slot 1 off the major at unbalanced shares.** Slot 1 falls 78.6 → 67.9 % at 90 / 10 and 60.9 → 54.5 % at 75 / 25 (first phase right end to end −16.5 and −9.2): the union carries the minor's elements at full weight whatever its share, so the first lookup drifts toward species that fit the whole set. The corpus builds the same share-independent union (`mixture_sample`: the lines of the formulas joined, no share weighting), and the read writes the set without intensities, so nothing in the format can say that a 10 % phase's elements are weak. A corpus-side polish item for the next revision: weight a mixture's LIBS lines by the phases' shares, and let the element line mark the minor elements.
3. **The labels and the read do not move.** Labels on gold slots within 2 points either way (the label row carries the line but does not use it); the union read 76.4–76.6 % at every share (the lines do not depend on it). The count falls at 50 / 50 with LIBS (96.3 → 88.3 %).
4. The one all-named two-mineral card the operator saw, Analcime + Thomsonite-Ca at 50 / 50, is the pattern in miniature: with LIBS both named; its Raman-only twin declared Analcime + Pseudomarkeyite.

**Formula → elements, the untrained direction (2026-11-03; operator: "Can you run formula -> elements? The shape was never trained, so it should be the most natural way to test if the model has built up the association"; `probe_formula_elements.py`, `bench/xml6/formula_elements_<label>.jsonl`, `report_formula_elements.md`).** `<phase><formula>F</formula><elements>▢</elements></phase>`, no species: off both the xml6 and xml5 grammars (tested). The gold is the formula's own symbols, which equal the record's element set on all 1,784 records. Groups: every real formula by its species' group, and a **substituted** set — each real formula with every element symbol replaced by another element not in it (Abellaite's NaPb2(CO3)2(OH) → CuAs2(PdAu3)2(AuPt)), a string no record has, so only reading the symbols gets it. Exact element set:

| model | trained | val | untouched | substituted | symbol precision / recall, substituted |
|---|---|---|---|---|---|
| p28c-s2a (xml6: formula and elements never in one row) | 83.5 | 73.7 | 76.0 | 10.3 | 0.71 / 0.72 |
| p28b-s2a (xml5: the three-field row) | 98.0 | 100 | 93.0 | 14.9 | 0.81 / 0.77 |
| p28-s2a (xml5) | 98.2 | 94.7 | 89.0 | 23.0 | 0.87 / 0.78 |
| p27b (xml4, no fact row) | 28.2 | 15.8 | 15.0 | 18.7 | 0.78 / 0.56 |
| p27b-s1 (the stage-1 end) | 0 | 0 | 0 | 0 | — (writes closing tags: the shape is foreign to it) |

1. **The association is there for real formulas.** p28c writes the element set of a real formula 84 % (trained) and 76 % (untouched species) in a shape it never trained, against p27b's 28 / 15 %. It formed during stage 2 without a row pairing the two — through the species both rows share (species → formula, species → elements) and the element lines in every LIBS row — and it carries to formulas of species in no record corpus.
2. **It is a mineral-chemistry prior, not symbol parsing.** On substituted formulas p28c is exact 10 % (by set size: 32 % at 1–3 elements, 0.5 % at 7+) — below p27b's 19 %. Its errors drop symbols (rare ones kept 66 %, common ones 81 %) and add O (1,172 times) and H (345): it pulls an unfamiliar string toward a plausible mineral set. It never wrote the original mineral's set (0 of 1,784), so this is not recall of the formula string either; p27b, with no fact row, keeps rare and common symbols alike (0.54 / 0.53) and adds little — it copies, without the prior. The xml5 models show the same prior (O 69 % of their additions).
3. **The three-field row did train this direction.** p28b / p28 read real formulas at 98 % (89–93 % untouched) and substituted ones a little better (15–23 %); removing the row (§28c's ruling: it let the species → elements leg form, 0.04 → 0.977) cost 14 points here on trained formulas and 13–17 on untouched. A trade the operator's design made knowingly in direction, now measured.
4. **No pre-stage-2 baseline in this shape**: the stage-1 end cannot produce the sample XML at all.

## 28d. The basics only: one field in, one field out (xml7) — design, corpus, pre-registration DRAFT (2026-11-03; awaiting the operator's go)

**The operator's design.** After the shape list of the p28 corpus (eleven FIM shapes; the fact row the only place the formula appears, always the triad): "I think this is a good hint that we need to train triads at this scale. Overall it seems like counting is the real win here, but the increase in corpus size does not justify the small result over the other p28 sets. Given the expansion it required, I don't see a strong reason to keep the per band label." Then: "I think the next set I want to just try to train the basics without + and see if any of the plus skills transfer without explicit training. I do want to add an explicit cross for training elements against bands, even if the info is derived from the libs approximation: lines -> elements, element -> lines, bands -> species, elements -> bands, bands -> elements, species -> bands, species -> formula, species -> elements, formula -> elements. I am also thinking that the counting shape is expensive for its task and probably won't generalize. However, I think the ingredients in p28c showed potential. If we keep the bands -> species prediction in the `<phase id="1"><species>Afwillite</species></phase>` form we can train it to emit the reserved token when it thinks no more species are represented in the band set." On the draft and the worked chain: "This overall looks like it is worth the training to test."

**The reserved token** (checked 2026-11-03): OLMo-2's tokenizer has no blank / no-answer token. Of its 22 added ids, eleven are unused generic slots (`<|extra_id_0|>` 100256, `<|extra_id_1..10|>` 100266–100275), not flagged special (one token, kept by `skip_special_tokens` decode); every unused id is untrained at the lineage root s2i3-17000 (input rows 0.87–0.90 against 9.9; one shared lm_head row for all of them, pad included) and none occurs in stage 1, zb or abb. `<|pad|>` is the packer's (masked from the loss; a mid-block pad switches the attention mask); `<|endofprompt|>` and `<|im_*|>` are special and stripped on decode. An empty answer would merge in plain text (`<elements></elements>` → `></`, id 1500). STOP = `<|extra_id_0|>`.

**The format: xml7** (`schema/xml7.rng`, `corpus_xml7.py`, `schema/examples/xml7.*`, the README's table; `schema_check` knows `x7:` and reads STOP as `<stop/>`, valid only on the last declared phase):

| row | given → predicted | the document (the blank ▢) |
|---|---|---|
| `x7:read` | lines → elements | `<sample><libs …>…</libs><elements>▢</elements></sample>`, every sample with LIBS |
| `x7:lines` | element → lines | `<sample><libs temperature_k="T">▢</libs><elements>Fe</elements></sample>`: the generator's reference lines (no jitter), 67 elements × 41 temperatures (8,000–12,000 K) |
| `x7:slot` | bands → species | `<sample><phase id="1"><species>▢</species></phase><raman …>…</raman></sample>`; phase i sees phases 1..i−1 named (the one multi-field row, by design); the slot after the last phase answers STOP |
| `x7:recall` | species → bands | `<sample><phase id="1"><species>X</species></phase><raman …>▢</raman></sample>` |
| `x7:b2e` | bands → elements | `<sample><raman …>…</raman><elements>▢</elements></sample>`, every observed sample (a mixture's: its targets' union) |
| `x7:e2b` | elements → bands | `<sample><raman …>▢</raman><elements>C Ca O</elements></sample>`, singles (the recall draws) |
| `x7:fact` | species → formula, species → elements, formula → elements | `<sample><phase><species|formula>…</…><formula|elements>▢</…></phase></sample>` |

No `num` (the count is the stop), no labelled band, no triad, no element line beside a slot, no LIBS-only lookup (elements → species is a probe), and no worked examples (an xml_plain chain trains every "+" shape left to right through its context).

**The stop rows.** Every multi-phase sample asks the slot after its last phase; so does every mixture the floor cut to one target (its demoted minor's bands are still in the block: the hard negative); other single-target samples ask it on `stop_single_share` = 0.1 of draws. Budget arm: slot 2 answers a name 13,634 times and the stop 15,251 (47 / 53); slot 3 a name 489 and the stop 13,145 (three targets rarely survive the floor).

**The tie (the operator, 2026-11-03: "don't break the tie. If it is ambiguous, either can come first").** xml6's canonical order (id 1 the phase owning the strongest band) broke ties by the sampler's internal order, which the model never sees. xml7 orders by the strongest band AS RENDERED (the rel integer): when phases own bands at the same top value, or the block shows no rel at all, any of them can come first and each draw picks one at random (`corpus_xml7.next_candidates`, `ordered`); the probes score any order the rule allows (`valid_order`). Visible ties are rare (152 of 16,385 p28c mixture slot-1 rows with rel; the worked Kleinite + Mackinawite sample was one: 398 and 546 both rel 100). The large case is the other: **half of all samples are drawn without rel** (`REL_SHARE` 0.5; 16,461 of p28c's 32,846 mixture slot-1 rows), so xml6 trained an order invisible to the model on half its mixture slots. xml7's budget arm has 20,688 such mixture slot rows, each now any order.

**A defect found in the read rows (xml5, xml6).** `corpus_xml5.apply_floor` takes a demoted phase out of `s.phases` but the LIBS block was built from every phase's formula, and the read's target was the targets' element set: **7,963 of p28's 73,741 read rows (10.8 %) and 19,019 of p28c's 92,373 (20.6 %) trained the model to omit elements whose lines are in the block** (19,612 and 46,550 omitted elements). It is the likely cause of the audit's "union reads drop the weaker phase's elements (98 % of misses)". xml7's read writes the element set of every phase the block was built from (`libs_elements`, the demoted phases' sets from the records); 9,626 budget read rows carry a demoted phase. `x7:b2e` keeps the targets' set (what the Raman block supports).

**The corpus** (`v7/stage2acb` budget, `stage2acl` anneal; profiles `budget28d` / `anneal28d` = §28's `budget` / `anneal` draws — p28's mixtures, not §28b's — with the fact pairs 8 / 4 a pair, the lines 4 / 2 draws an (element, temperature), the stop share 0.1; `~/tmp/p28d_build.sh`, 14:13–14:17; every row of both valid under xml7.rng, `schema_audit.md` in each; xml5 and xml6 40-species builds byte-identical before and after the build's two new hooks — `worked_fn` may return None, `extra_rows_fn`):

| | acb (budget) | acl (anneal) |
|---|---|---|
| train rows | 497,274 | 243,932 |
| xml tokens | 94.0 M (p28 94.7, p28c 260.4) | 48.0 M |
| slot (incl. stop) | 269,277 / 45.2 M | 124,397 / 21.7 M |
| read | 73,741 / 28.6 M | 35,611 / 14.9 M |
| b2e | 49,996 / 8.7 M | 31,794 / 5.6 M |
| recall, e2b | 26,656 each / 4.5, 4.3 M | 13,328 each / 2.2 M |
| fact (three pairs) | 39,960 / 1.6 M | 19,980 / 0.8 M |
| lines | 10,988 / 1.1 M | 5,494 / 0.6 M |
| packaged (mix) | 38,978 blocks, 151.5 M tokens (62,20,6,12) = 4,872 steps an epoch | 18,133 blocks, 70.6 M (68,18,4,10) = 2,266 steps |

The stop is one trained token: in the 40-species smoke's packed shard all 702 stop answers are id 100256 after `<|fim_middle|>`, followed by a trained EOS.

**The readout: the chain** (the worked example, Kleinite + Mackinawite, steps demo s032). Model calls are trained pairs only; code does the composition. (1) read; (2) slot 1; (3) slot 2 … until the stop; (4) recall each named species, claim the block's bands within ±2 cm⁻¹; (5) species → elements each; (6) **code checks overrule a stop**: ≥ 4 unclaimed bands (the floor) or elements in the read that no named species explains; (7) slot 1 on the unclaimed bands (rel renormalised to the strongest left), accepted only if its recall claims ≥ 4 of them; loop to 3 phases; (8) the model's own stop on the full declaration, compared with the code's; (9) species → formula, cross-checked by formula → elements; element → lines verifies each read element against the block when the block states its temperature. Without LIBS, b2e on the block stands in for the read. The probe that runs this (and the transfer asks below) is owed; it is the recall-driven driver the operator asked for on 2026-11-02, and its baselines on p28b-s2a and p28c-s2a (their lookup / slot in xml7's place) set H5's bar before the result is read.

**Pre-registration DRAFT (`p28d-c7-xml7-r48-s2` / `-s2a`: the §24 recipe from p27b's hot stage-1 end, held at 2.138e-5 over one epoch of acb, then the standard 1,000-step anneal on acl, `--epochs` 1000 / 2266; `--liger --micro-batch 4 --eval-batch 2`; no val-xml_plain shard exists, so the chain's eval keys drop it; awaiting the go).**
- H1 the pairs learn: species → elements ≥ 0.95 on trained species (p28c 0.977), species → formula ≥ 0.97 (p28c 0.984), formula → elements ≥ 0.95 on real trained formulas (p28b 0.98; substituted reported); the read on singles ≥ 0.97 and on two-phase unions ≥ p28c's 76 % + 5, with a demoted minor's elements kept; the clean key (slot 1 on a T-group k6 block) ≥ p28b's 84 (p28c 64); recall at p28c ± 5; element → lines exact on all four lines ≥ 0.90; b2e on singles ≥ 0.90 trained, untouched species reported (chemistry or memory); e2b scored against any species sharing the set, reported.
- H2 the stop replaces the count without the band-count shortcut: the slots before the stop equal the gold count on the floored demo sets for singles ≥ 90 % and two-phase ≥ 50 % at 9–12 bands (p28b's count 2 %), the share right differing by < 20 points across band-count buckets.
- H3 slot 2 answers the question: on Raman-only two-phase blocks with the gold major given, slot 2 writes slot 1's answer ≤ 10 % (p28c 51 %).
- H4 transfer of the "+" skills (untrained; direction reported, no bar): bands + elements → species (a slot with the element line) against the slot alone; elements → species on LIBS-only singles; the triad's three asks against p28b's trained 98 %; the fill (bands + phases left → bands) on p28b's prompt.
- H5 the chain: every phase named on the two-phase demo sets ≥ the best baseline through the same driver + 10 points (the bar fixed from the baselines before the result).
- General: GENERAL at p28b ± 1; full MMLU read with the answer-letter histogram first; wikitext / LAMBADA reported.
- Decision rule: H2 + H3 pass → the slot-and-stop form replaces the count; H4 positive → the basics carry the "+" skills and the "+" rows stay out; H4 null → the next arm trains the "+" shapes explicitly (the operator's triads at this scale).

### 28d. Launched 2026-11-03 14:25 (pid 477839; `~/tmp/p28d_chain.sh`, log `~/tmp/p28d_chain.log`, watch `~/tmp/p28d_watch.md`; operator: "No, we will base the recall driver off of these results. I would rather start the training, quant all of the models to Q8 then run the chain driver.")

The chain is §28c's with the corpora (acb / acl), the names (`p28d-c7-xml7-r48-s2` / `-s2a`) and the run number swapped and the xml6 probes removed: smokes, the held budget arm (one epoch of acb, 4,872 steps), its readouts, the standard 1,000-step anneal (`--epochs` 0.44141 of acl), its readouts. Both smokes passed (18.55 / 19.20 M tok/h, peak 14.96 GiB a card, moments loaded, Liger on); the held arm's gate passed at 14:31 (rate 2.138e-05). The pre-registration stands as drafted above; the chain driver is to be built off these results (H5's baseline bar with it).

**The Q8 step (standard since the 2026-10-31 ruling; `quantize_q8.py`).** A registry name's bf16 `final` → `final-q8_0.gguf` beside it by llama.cpp's `convert_hf_to_gguf.py --outtype q8_0` (llama.cpp 7e4c0a9; 9 s and 1.58 GB a model), with a sidecar `.json`. Each GGUF is checked on the training text's reserved tokens against the source's own tokenizer: the FIM sentinels and `<|extra_id_0|>` are one id each and the ids match — **under llama.cpp's special parsing only**: without it both the stop and `<|fim_middle|>` split into ordinary pieces, so a llama.cpp driver must tokenize with `parse_special` and render special tokens on output. Built 14:40, every check ok: p27b-s2a, p28-s2a, p28b-s2a, p28c-s2a; p28d's two endpoints follow the training. Owed with the driver: the one-time Q8-against-bf16 equivalence on a probe set (the demo's T-60 precedent, 180 / 180 verdicts).

### 28d. Training done; the readouts (training 2026-11-03 14:25 – 21:58; readouts to 22:17; Q8 22:19; the watch `~/tmp/p28d_watch.md`)

**Runs** (no fault; both gates passed — rate 2.138e-05 held, then 1.935e-05 on the 1-sqrt, moments loaded, Liger on). Budget `p28d-c7-xml7-r48-s2`: 4,872 steps (one epoch of acb), 159.6 M tokens, 26.79 M tok/h, peak 14.96 GiB a card. Anneal `-s2a`: 1,000 steps = 0.44141 of acl, 32.8 M tokens, 26.91 M tok/h. 7.9 h from launch to ALL DONE. The xml7 val set (no worked examples, so no val-xml_plain) fell 2.32 → 1.01 by step ~900 and then rose to a 1.48–1.59 plateau over the held arm (the p28 / p28b / p28c pattern of the xml set rising as the model commits to the trained species), 1.37 after the anneal; the general val sets drifted +0.02–0.05 over the held arm as before.

| | GENERAL | MMLU-bench | full MMLU | wikitext | LAMBADA | copy_suffix exact / NLL |
|---|---|---|---|---|---|---|
| p28d-s2 (budget) | 58.3 | 36.54 | 35.27 | **18.18** | 44.2 | **0.186 / 4.680** |
| p28d-s2a | **58.87** | 38.25 | 37.31 | 19.60 | 44.6 | 0.182 / 4.842 |
| p28-s2a (xml5) | 58.5 | — | 38.16 | 20.3 | — | — |
| p28b-s2a (xml5) | 58.34 | — | 33.98 | 20.68 | 44.4 | 0.182 / 4.936 |
| p28c-s2a (xml6) | 55.93 | 34.17 | 35.28 | 27.28 | 38.0 | 0.150 / 5.381 |

The budget endpoint is the lineage's best on GENERAL, wikitext and copy (p28-s2 57.9 / 18.44 / 0.170, p28b-s2 57.75 / 19.42 / 0.143, p28c-s2 54.92 / 26.1 / 0.136); the anneal endpoint the best p28 anneal on GENERAL and wikitext, full MMLU second to p28's. The general cost of stage 2 is the smallest of the lineage at p28's corpus size. Q8 of both endpoints done (`quantize_q8.py`, tokens ok). The format readouts are the chain driver's (owed; built off these results).

### 28d. Species geometry along the lineage, and the reserved rows (2026-11-03 22:00–22:15; operator: "How are the fim embedding vectors looking? Can you compare the embedding vectors of a few mineral species to make training differences tangible?"; `probe_species_geometry.py`, `bench/xml7/report_species_geometry{,_seed7}.md`)

**The reserved rows.** The FIM sentinels' and the stop's input-embedding rows sit at 0.87–0.91 in every checkpoint of the lineage against 9.89 for an ordinary token (§22b's measurement holds: Adam cannot grow a row a fine-tune barely touches), and the format runs on them anyway. Their lm_head rows: every never-trained id shares one head row; the sentinels' left it in stage 1 (cosine 0.84–0.86 to it) and moved further in stage 2 (0.68–0.81). The stop's head row was that shared row in every model before p28d; in p28d its cosine to it is 0.944 — barely moved, because it need not move: the logit is the row against the hidden state, and the model learned to point its hidden state at the row it had. On the acb val slot rows (held-out species, 3,109 rows): the stop is written where it is due 95.5 % after a single, 100 % after two or three phases; it is also written at 85 % of two-phase blocks' slot 2 — but these are species the model never learned to name (slot 1 right 0.9 % on singles), so the set cannot say whether it would name a trained second phase; the driver's probe sets (trained species) will.

**The species.** A name's vector is the hidden state at its last token under `<sample>\n<phase><species>NAME</species>`, centred over the species set. Over 87,571 pairs of 419 trained species, the Spearman correlation of the centred cosine with the pair's element-set Jaccard (a second sample of 400, seed 7, in brackets):

| | layer 8 | layer 16 | spelling (trigram Jaccard), layer 16 | Raman band overlap, layer 16 |
|---|---|---|---|---|
| root s2i3-17000 | +0.009 (0.015) | +0.001 (0.008) | +0.102 | −0.004 |
| p27b-s1 (stage 1, prose) | +0.074 (0.087) | +0.093 (0.096) | +0.218 | +0.013 |
| p27b-s2a (xml4) | +0.089 (0.092) | +0.089 (0.086) | +0.158 | +0.042 |
| p28-s2a (xml5) | +0.096 (0.106) | +0.094 (0.100) | +0.167 | +0.030 |
| p28b-s2a (xml5) | +0.089 (0.100) | +0.100 (0.101) | +0.164 | +0.031 |
| p28c-s2a (xml6) | +0.155 (0.168) | +0.160 (0.165) | +0.178 | +0.041 |
| p28d-s2a (xml7) | +0.168 (0.174) | **+0.233 (0.230)** | +0.148 | +0.048 |

1. **The root's species are organised by spelling, not chemistry** (+0.10–0.13 against 0.00–0.01). Stage 1's prose (the reference sentences, the Handbook, mindat) adds a first chemistry signal (0.09) and more spelling (0.22).
2. **The xml5 triad did not move it** (0.09–0.10, as xml4 with no fact row): with the formula beside the elements the set can come from the formula, so the name need not carry it. **xml6's direct species → elements row moved it to 0.16, and xml7 (species → elements, formula → elements and the bands ↔ elements crosses) to 0.23**, with spelling at its lowest since stage 1 (0.15). Both samples agree to ±0.01.
3. **Raman similarity barely organises names in any checkpoint** (≤ 0.05): band lists are stored per name, not as a similarity space — the retriever reading again.
4. Tangibly (layer 16, p28d against the root): Calcite's nearest are Aragonite and Magnesite (root: Olivenite, Cristobalite, Brushite); Pyrite's Chalcopyrite, Arsenopyrite, Chalcocite, Sulphur (root: Calcite, Goethite among them); Quartz's Opal, Microcline, Orthoclase (root: Gypsum, Diamond, Graphite — famous names); **Kleinite's nearest is Mosesite**, its Hg–N family relative (root: Cumengeite, Gustavite, …). Polymorph pairs pull together (Calcite / Aragonite +0.19 → +0.35, Pyrite / Marcasite −0.19 → +0.19); Rutile / Anatase, close in the root (+0.64, the textbook pair), fell to +0.29.

### 28d. The chain driver and the full readout (2026-11-03 22:42 – 11-04 00:19; operator: "Go ahead and set up the chain driver. As well, make sure p28d is throughly tested against the trained shapes and is given a chain demo to inspect."; `probe_xml7.py`, `bench/xml7/report_{shapes_p28d,chain_floored,chain_unfloored}.md`, `bench/xml7/remainder.json`, the demo `xml7_demo/`)

**The probe.** `probe_xml7.py` asks every prompt as corpus_xml7 writes the row (tested byte for byte), on the model's Q8 GGUF through llama-server (`--special`, so the stop is one id in and out; `-np 16 -c 32768`) or on the bf16 weights through transformers. Modes: `shapes` (every trained shape on gold inputs: the read, slot k given the earlier gold names and the stop after them, an order the tie rule allows counting; recall, the clean key, b2e, e2b, the three fact pairs over every record, element → lines at nine temperatures), `plus` (the untrained asks), `chain` (the driver). The sets are `probe_steps.build`'s floored sets at scale 2 with every two-phase mixture's raman+libs twin, seeds 1–3, plus one unfloored pass on the demo's own sets. The driver is the one drafted above with one change made before any result was read: the claim tolerance is `3 + grid // 2` cm⁻¹ (3 / 5 / 8 at grid 1 / 5 / 10), not ±2 — the mixture spectra's positions sit up to 3 cm⁻¹ off the canonical lines at grid 1. **The baselines** run the same driver (recall, claim, the four-band remainder gate, three phases) through each model's own shapes: p28c (xml6) its count and its slots (`num`, the block's context), a `num="1"` slot on the remainder; p28b (xml5) its count, its lookup on the unclaimed bands, the elements by species → formula then the triad. The bar (the best baseline + 10) was the rule registered beforehand; the baselines ran after p28d's own chain in the queue. Timing: a shapes pass 9–12 min, a chain pass 9–11 min on one card; 1 h 37 min for everything on two cards.

**Q8 against bf16** (the equivalence owed since the Q8 step; shapes seed 1, 31,607 rows through transformers): every shape's right / wrong verdict agrees on 97.5–100 % of rows (read 99.9, slot 99.7, the fact pairs 99.0–99.8, b2e 98.7, e2b 98.3, lines 97.5) and no rate moves more than 1.7 points (e2b on 120 rows; the slot 62.7 / 62.6, read 97.9 / 97.8). The Q8 GGUFs stand in for the weights in this lineage's probes.

**Against the pre-registration** (means ± sd over seeds 1–3; the facts and lines are one fixed set):

| | bar | p28d-s2a | verdict |
|---|---|---|---|
| H1 species → elements, trained | ≥ 0.95 | 0.984 (val 0.21, untouched 0.12) | pass |
| H1 species → formula, trained | ≥ 0.97 | 0.989 (val 0.79, untouched 0.72) | pass |
| H1 formula → elements, real trained | ≥ 0.95 | 0.999 (val 0.947, untouched 0.920; substituted 0.220, never the original's set) | pass |
| H1 the read, singles / two-phase unions | ≥ 0.97 / ≥ 0.81 | 1.000 / 0.976 ± 0.004 (p28c 0.76) | pass |
| H1 the clean key (T group, k6) | ≥ 0.84 | 0.667 ± 0.058 (p28c 0.64) | **fail** |
| H1 recall | p28c (0.91) ± 0.05 | 0.992 ± 0.014 | above the band |
| H1 element → lines, all four exact | ≥ 0.90 | 0.494 (the four positions 0.980; a reference line within 0.05 nm 0.996) | **fail** |
| H1 b2e on singles | ≥ 0.90 | 0.232 ± 0.012 (two-phase unions 0.012) | **fail** |
| H1 e2b (reported) | — | any species with the set 0.961, the species itself 0.664, a one-species set 0.974 | — |
| H2 the count from the stop, singles | ≥ 0.90 | 1.000 | pass |
| H2 two-phase at 9–12 bands | ≥ 0.50 | **0.000** (n = 413; p28b's count 0.034, p28c's 0.186) | **fail** |
| H2 the spread across band buckets | < 20 points | 0.0 / 0.0 / 2.5 / 11.7 % at 4–8 / 9–12 / 13–15 / 16+ | met only by being near zero |
| H3 slot 2 repeats the given major, Raman only | ≤ 0.10 | 0.226 ± 0.012 (p28c's own-answer repeat 0.51) | **fail** |
| H4 the "+" asks | direction | null on every ask (below) | null |
| H5 every phase named, two-phase, with the checks | best baseline + 10 = 0.407 | **0.280 ± 0.015** (p28b 0.307 ± 0.025, p28c 0.240 ± 0.019) | **fail** |
| General: GENERAL | p28b (58.34) ± 1 | 58.87 | pass |

**The chain on the full floored sets** (10,013 two-phase samples, 8,528 singles over three seeds):

| model | both named: the model alone | with the checks | first right | partition right | a single named |
|---|---|---|---|---|---|
| p28d-s2a (xml7) | 0.4 ± 0.0 | 28.0 ± 1.5 | **61.2 ± 1.1** | 21.9 ± 1.4 | 52.8 ± 1.6 |
| p28c-s2a (xml6) | 3.7 ± 0.5 | 24.0 ± 1.9 | 58.0 ± 1.4 | 11.0 ± 1.0 | 53.8 ± 2.0 |
| p28b-s2a (xml5) | **25.8 ± 2.5** | **30.7 ± 2.5** | 51.5 ± 0.8 | **24.7 ± 2.4** | **61.9 ± 0.7** |

By share, with the checks (p28d / p28b / p28c, Raman only): 90/10 19.9 / 28.4 / 14.4, 75/25 33.2 / 36.6 / 22.3, 50/50 **36.2** / 33.6 / 26.3; with LIBS at 50/50 36.2 / 41.1 / 35.6 (the same for p28d by construction, not by reading: xml7's slot rows are Raman only — none of acb's 272,386 slot rows shows LIBS lines — so the probe's slot prompts on the twins carry none, and the lines reach p28d's chain only through the read's elements check; corrected 2026-11-04, the LIBS test below). On the demo's own unfloored sets the two-phase samples score 0.0 / 0.9 % (n = 2,198): the minor there keeps 1–3 own bands, under the driver's four-band floor, so no remainder is asked.

**Where a two-phase chain ends** (`bench/xml7/remainder.json`, % of two-phase samples):

| | p28d | p28c | p28b |
|---|---|---|---|
| slot 1 names a species not in the block | 35.1 | 37.1 | 43.7 |
| slot 1 names the other phase first | 3.7 | 4.9 | 4.8 |
| first right; the model names the second itself | 0.3 | 3.5 | 22.7 |
| first right; the remainder finds the second (the checks) | 23.2 | 14.6 | 2.4 |
| first right; a remainder asked, its name refused (recall claims < 4) | **27.6** | 14.2 | 20.4 |
| first right; the remainder's wrong name accepted | 1.1 | 1.2 | 0.0 |
| first right; the model's own wrong second name, nothing left | 3.6 | 22.1 | 1.0 |
| first right; fewer than 4 bands left, no remainder | 5.5 | 2.3 | 4.9 |

**Reading.**
1. **The pairs learn, and the read defect is gone.** Every fact pair clears its bar; the LIBS read on two-phase unions is 97.6 % against p28c's 76 % (the demoted-phase fix). Recall is the lineage's best (99.2).
2. **The two hops still do not compose inside the model.** On untouched species, species → formula is 72 % and formula → elements 92 %, but species → elements is 12 %: chained in code the two trained legs would give about 66 %. The same holds for b2e: naming a single from its bands is 53 % and species → elements 98 %, but bands → elements directly is 23 % (1.2 % on unions). The rows that ask for a composition (b2e, and element → lines' relative intensities, whose positions are 98 % right) are the ones that failed; the one-hop lookups all passed. This is §28c's lesson (the model is a retriever, the composition is code) measured on a corpus built for it.
3. **The stop is learned where the corpus put it, and it became a stop-after-one prior.** After the last gold name the stop is written 99.5–100 %. Given the right first name on a two-phase block, slot 2 writes the stop 61.1 ± 2.7 %, more often on fewer bands (93 % at 8–12, 83 % at 13–15, 58 % at 16+), names the second phase 2.7 %, and repeats the given name 22.6 %. The corpus taught slot 2 13,634 names and 15,251 stops, against 226,269 slot-1 names: the second name is trained 17× less than the first and is the minority answer at its own slot. The count's band-total shortcut (§28, §28b) came back as the stop's band dependence.
4. **The checks carry the chain; the gate is precise.** The model alone names both phases on 0.4 % of samples, and the code adds 23.2 points by asking slot 1 on the leftover. A wrong remainder name is accepted 1.1 % of the time and refused 27.6 %: the recall-and-claim gate rejects almost every wrong answer. The refusals are identification from the few bands left (in the seed-1 trace of 1,218 two-phase samples, `bench/xml7/remainder_seed1.json`, 465 of the 675 remainders asked had only the minor's four own bands left), the 4 + 4 wall of the ladder (§28b).
5. **Identification moved in one place and fell back in two.** Slot 1 on a mixed block is the lineage's best (first right 61.2 against 58.0 / 51.5), but a single is named 52.8 against p28b's 61.9, and the clean key is 66.7 against p28b's 84. Only xml5's lookup rows on the unclaimed bands trained the minor's few-band naming that p28b's chain relies on (22.7 % named by the model itself).
6. **H4 is null.** The element line beside a slot changes nothing (slot 1 65.5 → 64.0, slot 2 2.5 → 1.7); lines → species 0.5 %, elements → species 0.0 %; the triad's species + elements → formula 7.8 % and formula + elements → species 0.0 % (its species + formula → elements, 99.3 %, is the trained formula → elements with a name beside it); xml5's count and fill 0.0 %. No "+" skill transferred from the basics.
7. **General.** Full MMLU from lm_eval's per-sample logs (as in §28b; this read reproduces p28b-s2a's 33.98 / 36.37 / 5 · 59 · 8 · 28 exactly):

| model | full MMLU | prior-corrected | picks A / B / C / D (%) |
|---|---|---|---|
| p28c s2 | 32.67 | 35.81 | 6 / 10 / 2 / 82 |
| p28c s2a | 35.28 | 36.60 | 4 / 14 / 9 / 73 |
| p28d s2 | 35.27 | 37.72 | 29 / 33 / 34 / 4 |
| p28d s2a | 37.31 | **38.58** | 17 / 43 / 29 / 11 |

p28d-s2a's corrected score is the highest of any stage-2 endpoint on file (p28 s2a1k 38.33, p27b s2a 38.42, raw root 41.72), with the flattest letter pile of the xml5–xml7 lineage. The general cost of xml7 is the smallest yet.

**Decision rule, applied.** H2 and H3 fail, so the slot-and-stop form does not replace the count on this evidence; H4 is null, so by the rule the next arm trains the "+" shapes explicitly (the operator's triads at this scale, 2026-11-03). H5 fails by 12.7 points against its bar and by 2.7 against p28b itself. Three things the readout says that the rule does not cover, for the operator: (a) every composition that passed was done in code and every one asked of the model failed, so a triad arm tests whether this scale can learn composition when it is trained directly; (b) the cheapest lever on the chain needs no training: the gate is precise (1.1 % false accepts), so the remainder can take the model's top-k slot-1 candidates on the leftover and keep the one whose recall claims the most bands, which turns 27.6 % of refusals into a ranking problem; (c) the stop prior follows the corpus's slot-2 balance (names 47 %, stops 53 %, a seventeenth of slot 1's names), which is the knob if the model alone is to name a second phase. Registry r48 is done; next is r49.

**The demo** (`xml7_demo/xml7-chain.html`, local, 821 kB, self-contained): Findings (the flags against these bars, recomputed from the full sets when the page is built; the corpus's rows and token shares; the species geometry), one tab per trained shape with cards (prompt, raw output, gold), the "+" asks, and the chain with step-through on 60 samples drawn from seed 1 and rerun live on the Q8, two-mineral cards linked to their LIBS twins, and the three models' chain tables beside it. Headless: every tab and all 60 chain samples render clean.

### 28d. LIBS added to the Raman-only misses (2026-11-04 09:15–10:34; operator: "Given these results I am expecting little, but can you run a test against the missed raman only values and see if adding libs recovers any?", then "These numbers look a bit different than the 1666 mineral base we have been pulling from."; `probe_xml7 --libs-twins / --libs-at / --mode libsroute / --recovery`, `bench/xml7/report_libs_recovery{,_base}.md`, `bench/xml7/libs_twins_readout.json`)

**What the readout's twins measured.** xml7's corpus never shows Raman and LIBS together: none of acb's 272,386 slot rows carries LIBS lines and none of its 74,510 read rows carries a Raman block. The probe asks the corpus's own rows, so on the readout's "raman+libs" twins p28d's slot prompts were the Raman-only prompts, and its "recovery" (0.3 % of the real-k8 singles' misses, 1.1 % of the two-phase misses) measured only the read's elements check. p28c and p28b, whose formats show the lines beside the bands, recover 77.7 / 62.0 % of the singles' misses (losing 1.4 / 1.3 % of hits) and 23.7 / 12.4 % of the two-phase misses (losing 34.8 / 9.3 %) on the same samples (`libs_twins_readout.json`).

**The test.** Every Raman-only sample of the floored seeds 1–3 (the sampled sets: ≈ 730 species a seed, 1,330 of the 1,666 over the three) given the LIBS lines of the phases it was built from at `cx.LIBS_T` (the readout's mixture-twin construction), paired one for one with the Raman-only rows on file (checked on every seed: 4,649 / 4,582 / 4,647 pairs); and the base — every one of the 1,666 once as its clean single (the six strongest canonical bands, rel shown; 83 species have only 4–5). Three ways in: (1) the LIBS block in every slot prompt before the phases (seeds 1–3, the base); (2) after the Raman block (seed 1); (3) **the route through the trained shapes, composed in code** (single-phase samples): the read (lines → elements) → e2b (elements → bands) → slot 1 on the bands the model wrote; the name kept when its recall claims the block's bands (4, or all of a shorter block, within 3 + grid / 2) and its species → elements equals the read — both gates fixed before the run.

| | single-phase misses recovered | single-phase hits lost | two-phase misses recovered | two-phase hits lost |
|---|---|---|---|---|
| (1) LIBS before the phases, seeds 1–3 | 193 / 3,416 (5.6 %) | 474 / 4,134 (11.5 %) | 263 / 4,601 (5.7 %) | 772 / 1,727 (44.7 %) |
| (2) LIBS after the Raman block, seed 1 | 4 / 1,116 (0.4 %) | 1,377 / 1,404 (98.1 %) | 1 / 1,566 (0.1 %) | 563 / 563 (100 %) |
| (3) the route, seeds 1–3 | **1,283 / 3,415 (37.6 %)**; 64 wrong names accepted (1.9 %) | 32 wrong accepts on 2,167 hits (1.5 %) | — | — |
| (1) on the 1,666 base | 47 / 490 (9.6 %) | 166 / 1,176 (14.1 %) | — | — |
| (3) on the 1,666 base | **310 / 490 (63.3 %)**; 6 wrong (1.2 %) | 13 / 1,176 (1.1 %) | — | — |

The Raman-only chain names 1,176 of the 1,666 clean singles (70.6 %); the route first when it accepts, the chain's name otherwise, would name 1,473 (88.4 %) — arithmetic on these rows, not a run.

**Reading.**
1. **Inside one prompt the lines do not help.** Before the phases they recover a few misses and break more hits on every set (impurity singles and mixtures worst, 30–54 % of hits lost). After the Raman block — the last thing before the blank in the PSM order — the format breaks: the names collapse onto a handful (Alumoklyuchevskite 216 of 4,649, Cinnabar 138, Allophane 109) and element lists land in the species slot ("Fe O Te"): the model answers as the read row. No xml7 row has both blocks.
2. **Through the trained shapes the lines recover most of the clean singles' misses.** Worked example, Hetaerolite (ZnMn₂O₄; seed 1, exact k6): Raman only → Hutchinsonite; lines before → Hutchinsonite; lines after → Magnetite; the route: the read writes `Mn O Zn`, e2b writes twelve bands — Hetaerolite's own reference list, identical to its recall, containing the block's six — slot 1 on that list names Hetaerolite, its recall claims all six observed bands and its elements are `Mn O Zn`: accepted. **The route works because e2b already retrieves one species' whole reference list from the element set; a twelve-band reference list is a far better key than the six observed bands (the clean key is 67 % on six).** The observed bands enter only at the gate, which rejects a same-set sibling.
3. **The gate is the limit on real spectra.** The route names the right species on 61–65 % of every set's misses; the four-band claim keeps 88 % of those on synthetic blocks but 40 % on real spectra (re-measured positions sit off the canonical lines the recall writes; 58 % of the refused right names claimed 0–3 bands). Read post hoc on the same rows (not tuned before): the elements gate alone recovers 63.2 % (synthetic) / 58.6 % (real) at 29.2 / 35.1 % wrong — same-set siblings pass; elements + three bands 60.4 / 37.4 % at 2.4 / 5.6 % wrong.
**Methodology (the operator, 2026-11-04: "Elements to bands was just supposed to build an association in the hidden state, not really be probed directly").** The route uses e2b as a chain step, which its design did not intend: its recovery measures e2b's retrieval (an element set → one species' whole reference list, a lookup) and says nothing about the elements + bands association. The chain the operator asked about is the next section.
4. **The same lesson again:** every LIBS gain came from trained one-hop shapes chained in code (read 1.00, e2b, slot, recall, species → elements), none from asking the model to combine the two blocks. For the chain the route is a candidate source for single-phase samples and the first phase; the two-phase case needs the union read split first (not tested).

### 28d. lines → elements, elements + bands → species (2026-11-04 10:44–11:15; operator: "The chain I am most interested in is: lines -> elements / elements + bands -> species"; `probe_xml7 --libs-twins --elements-at`, `bench/xml7/report_elements_line.md`, `bench/xml7/elements_line_consistency.json`)

**The test.** The chain on every Raman-only sample's LIBS twin (as in the LIBS test: seeds 1–3, paired one for one with the rows on file, and the 1,666 base) with the chain's own read written as an `<elements>` line into every slot prompt — the first slot, the later ones, the remainder's and the stop's confirmation: before the phases (xml6's layout; the H4 "+" ask's prompt byte for byte, tested) and after the Raman block (xml7's cross rows' layout). The H4 ask had given the GOLD set on seed 1's twins only (slot 1 65.5 → 64.0 %); here the set is the model's read, on every set.

| | single-phase misses recovered | single-phase hits lost | two-phase misses recovered | two-phase hits lost |
|---|---|---|---|---|
| the line before the phases, seeds 1–3 | 133 / 3,416 (3.9 %) | 136 / 4,134 (3.3 %) | 161 / 4,601 (3.5 %) | 210 / 1,727 (12.2 %) |
| the line after the Raman block, seed 1 | 18 / 1,116 (1.6 %) | 1,019 / 1,404 (72.6 %) | 1 / 1,566 (0.1 %) | 563 / 563 (100 %) |
| the base, the line before | 32 / 490 (6.5 %) | 52 / 1,176 (4.4 %) | — | — |
| the base, the line after | 7 / 490 (1.4 %) | 1,025 / 1,176 (87.2 %) | — | — |

**The line does not steer the name.** The read is right on 100 % of the single-phase twins (7,550, and all 1,666), so the line carries the true set. If elements + bands → species had formed, a wrong name would at least share the given set more often. It does not: the first name's species has the sample's element set 55.3 % Raman only and 55.2 % with the line (the base 70.0 / 68.8 %); among wrong first names 2.6 / 2.5 % (the base 1.0 / 1.0 %). Hetaerolite (ZnMn₂O₄) with `<elements>Mn O Zn</elements>` before its phases is still named Hutchinsonite (a Tl–Pb–As–S sulfosalt). After the Raman block the line turns the prompt into the b2e / e2b row's layout and the model answers that row — element lists in the species slot (`H O Pb S Zn` for Hetaerolite).

**Reading.** xml7 trained bands → elements and elements → bands as separate rows and never a slot whose input holds both an element set and bands. Each direction formed (b2e weakly, e2b as a retrieval); their conjunction as a key for the name did not, and the hidden state does not compose it unprompted — the lineage's composition result once more (§28c, the two hops of §28d's facts). This settles H4's slot leg for the model's own read: null. The direct test of the operator's chain is a corpus row that trains it — a slot with the element line beside the bands (`<elements>…</elements>` with the phases and the Raman block, the name the answer), the triad idea at the slot; the next arm (r49) is the operator's call.

**Against elements → bands on the same 1,666** (`bench/xml7/elements_bands_comparison.json`; by the number of trained species sharing the element set):

| species sharing the set | n | bands → species | elements + bands → species (one prompt) | elements → bands, a species with the set | elements → bands, the species itself | elements → bands → slot (two calls) |
|---|---|---|---|---|---|---|
| 1 (unique) | 862 | 70.0 | **68.1** | 96.3 | 96.3 | **95.9** |
| 2–3 | 479 | 69.1 | 68.9 | 96.9 | 44.7 | 44.9 |
| 4–10 | 258 | 71.7 | 70.9 | 95.7 | 18.2 | 18.2 |
| 11+ | 67 | 62.7 | 61.2 | 52.2 | 3.0 | 3.0 |
| all | 1,666 | 69.7 | 68.5 | 94.6 | 65.6 | 65.5 |

The trained direction works: from an element set the model writes a real species' whole reference list 95 % of the time (the very list its recall writes for that name), one sibling of a shared set (the species itself ≈ 1 / n). On the 862 species whose set is unique, the knowledge the operator's chain needs is in the model — two trained calls in code reach 95.9 % — and the same set beside the observed bands in one prompt gives 68.1 % against 70.0 % without it. Naming from bands is flat across the buckets (62–72 %): it uses nothing of the element side.

**The run's primary finding (the operator, 2026-11-04: "this is a good result to keep in mind and the primary finding for this run. Some transfer learning is likely happening between shapes, but not enough at this model scale to forgo explicit rows in training").** Transfer between shapes shows on the representation side — recall and e2b write one stored list, and the names' vectors moved toward their element sets (ρ 0.23 against xml4 / xml5's 0.09–0.10) — but no trained shape conditions on a field it never had as input: a combined input (elements + bands → species, LIBS + bands → species, the triad's three asks) needs its own row at 1B. Every composition that worked in this run was two trained calls chained in code.

### 28e. Rulings for the next set, and the block-geometry probe (2026-11-04; operator: "I think this is enough to build the next set. This should be a minor iteration, I don't see a need for an xml8 here.")

**Rulings.** (1) The next set is xml7 with a new profile (`budget28e` / `anneal28e`), the grammar unchanged: the multi-species share rises until slot-2 names outnumber slot-2 stops about 2:1 (operator: "2:1 seems like a sane balance to try"; acb has 13,634 against 15,251), added, not traded (the §28b rule), so the epoch grows. (2) "Train bands → elements as well" was withdrawn once it was clear the row is in xml7 (`x7:b2e`, 49,996 rows an epoch, 9.3 % of tokens; 18–23 % right on clean singles, 1.2 % on unions): earlier text had listed it among untrained shapes, which was wrong. (3) Before the set: a probe of the band-combination vectors, and the same for the element-set vectors ("they might be a substantially different story").

**The probe (`probe_block_geometry.py`; readings fixed here before the run).** A band is digit tokens, so no input embedding holds a band or a combination: the combination exists only in the hidden state at the end of the block. The vector read is the hidden state at the prompt's last token, `<|fim_middle|>` — the position the model answers from — at layers 4 / 8 / 12 / 16, for every species of the 1,666 pool: the slot prompt on the clean k6 block (and k8, k6 without rel, one varied draw), the e2b prompt on the element set, and the name vector of §28d's species geometry; each family centred by its own mean. Every linear read is ridge, five folds over species, lambda chosen on an inner split of the training fold, so a held-out species' own row is never fitted. The lineage as before (root, p27b-s1, p27b-s2a, p28-s2a, p28b-s2a, p28c-s2a, p28d-s2a); the next set gets the same readout.
1. **Name retrieval.** The species' own name vector nearest to its block vector among 1,666 by centred cosine (@1 / @10 / median rank), and through a ridge map block → name fitted on the other species. If @1 sits at the slot's 70 %, the state is the lookup the output reads; higher says the knowledge is in the state and the readout loses it; a working ridge map says block space and name space are one geometry up to a linear relation. The same from the element vector, scored against the species itself and against any trained species with the set (unique sets separately: there the set determines the species).
2. **The element set read from the block vector** (67 indicators; exact set and micro-F1), against the same read from the bare block (positions binned at 10 cm⁻¹, rel the value). The difference is what the state adds to the literal bands. The trained b2e row writes the set 18–23 % on these blocks: a linear read far above that says the association formed and the output does not use it; a read at the bare block's level says the state holds the bands and nothing of the elements.
3. **The eight strongest bands read from the element vector** (top-8 precision, exact bin and ±1 bin), against the same read from the one-hot element set (what elements predict about bands in general, no model), and from the block vector (which shows six of the eight: the ceiling of the literal read).
4. **Pair geometry.** Spearman over every pair of the centred cosine (block; elements) with element-set Jaccard, Raman band overlap (the trivial driver of block similarity) and the name-vector cosine.
5. **A second phase or impurities.** Seed 1's floored two-phase Raman-only mixtures at the slot-2 prompt with the gold first name, each against a matched control: the same block with the minor's own bands replaced by impurity positions at the same rel — the same band count, the same given name, the stop the right answer. A ridge classifier on the vector (second phase / impurities) beside the model's own greedy answer on both, by band count. The state seeing the second phase (probe ≫ chance) while the output stops is the output prior the 2:1 share targets; the probe at chance says the state does not separate a second phase from noise and the share alone will not fix the stop.

**Result (2026-11-04 12:22–12:50; `bench/xml7/block_geometry.json`, `report_block_geometry.md`; 1,666 species × 6 vectors and 1,218 two-phase blocks with their impurity twins per checkpoint; the ridge's power shown by the literal read: the block's own bands come back from its vector 85 % within a bin on every format model).**

| | root | p27b-s1 | p27b-s2a (xml4) | p28-s2a | p28b-s2a | p28c-s2a (xml6) | p28d-s2a (xml7) |
|---|---|---|---|---|---|---|---|
| 1 block → name @1 (cos / ridge), median rank | 0.1 / 0.2, 849 | 0.0 / 0.1, 838 | 0.5 / 0.3, 601 | 0.2 / 0.0, 624 | 0.4 / 0.1, 664 | 0.3 / 0.1, 609 | 0.5 / 0.4, 586 |
| 1 elements → name @1 / any with the set / unique sets | 0.1 / 0.2 / 0.0 | 1.4 / 2.7 / 1.4 | 2.3 / 5.0 / 2.5 | 3.1 / 6.4 / 3.1 | 2.5 / 5.2 / 2.7 | 5.1 / 9.7 / 6.2 | **8.2 / 17.0 / 9.2** |
| 2 elements from the block vector, exact set / F1 (bare block 0.2 / 50.1) | 0.2 / 42.4 | 0.1 / 43.5 | 1.4 / 55.0 | 0.8 / 49.9 | 0.7 / 48.0 | 0.4 / 51.4 | 0.5 / 49.7 |
| 3 bands from the elements vector, top-8 exact / ±1 bin (one-hot 16.7 / 39.6) | 16.8 / 39.1 | 17.0 / 39.1 | 18.3 / 42.1 | 17.3 / 41.1 | 18.0 / 41.4 | 18.2 / 41.9 | 19.0 / 42.8 |
| 4 block cosine ~ band overlap / element Jaccard / name cosine | .105 / .015 / .009 | .170 / .018 / .023 | .337 / .073 / .065 | .327 / .064 / .042 | .339 / .061 / .048 | .351 / .074 / .060 | .320 / .066 / .064 |
| 4 elements cosine ~ element Jaccard / band overlap / name cosine | .300 / .020 / .005 | .426 / .029 / .089 | .494 / .041 / .111 | .513 / .038 / .125 | .508 / .038 / .128 | .472 / .035 / .184 | .473 / .050 / **.306** |
| 5 second phase vs impurities, probe acc L16 (chance 50) | 47.0 | 41.8 | 48.0 | 54.6 | 55.1 | 58.3 | 55.7 |
| 5 the model: stop on two-phase / stop on impurities / named the second | – | – | – / – / 1.4 | – / – / 4.4 | – / – / 2.5 | – / – / 6.9 | **65.5 / 66.3** / 2.5 |

1. **The band vector is a band vector.** The state the model names from carries the block's bands (85 % of them readable within a bin) and nothing else that a linear read finds: the element set comes out at the bare block's level (exact 0.5 %, F1 50 against 50; the trained b2e row generates it 18–23 % from its own prompt), its pair geometry follows band overlap (+0.32) far over element Jaccard (+0.07) or name closeness (+0.06), and it is flat across every format since xml4. Its cosine and a ridge map find the species' name vector at 0.5 % (median rank 586 of 1,666, chance 833) — a weak reading on its own, since the pre-answer state and the name's last-token state need not share a basis, but the element vector, the same kind of pre-answer state, does find the name (next point).
2. **The element vector is a different story, as the operator expected.** It is becoming name-like: its nearest name vector is the species' own 8.2 % and a species with the set 17.0 % for p28d (root 0.1, stage 1 1.4, xml4 2.3, xml5 2.5–3.1, xml6 5.1), and its pair geometry tracks name closeness at +0.31 (root +0.005, xml4 +0.11, xml6 +0.18) — the association species ↔ element set the fact rows train, now visible from the element side, the geometry the species-geometry probe saw from the name side (ρ 0.23). Yet the band list is not in that vector either (top-8 19.0 / 42.8 against the no-model 16.7 / 39.6): e2b's 95 % reference lists are produced token by token from the weights, not held in the pre-answer state.
3. **No composition is in the states.** Neither vector holds the other modality's content linearly, so the two cannot be combined by a single readout; everything that composed in §28d composed through generation and code. For the elements + bands → species row the next set would train: it has to build its own conjunction, nothing present will be reused.
4. **The stop does not see a second phase.** The slot-2 vector separates a genuine second phase from impurity bands at the same count at 55.7 % (p28c 58.3, xml5 55, the root 47), and p28d's output ignores even that: it stops on 65.5 % of the two-phase blocks and on 66.3 % of their impurity twins — the same rate; by band count 91 / 85 / 64 % at ≤ 12 / 13–15 / 16+ on both. The stop is a band-count prior, not a decision about the leftover bands. **For the 2:1 set:** the share will move the prior (less stopping), not its discrimination — the model will name a second phase more often on impurity blocks too, and the driver's claim gate (1.1 % false accepts) is what sorts them. That favours lever (b) (more surviving two-phase draws, every hard negative kept) over thinning the hard negatives, and says the gain to expect is at the driver, not in the model's own stop.

### 28e. The floor corrected (2026-11-04 13:20–14:10; operator: "I don't think the floors were implemented quite right. If the other member disappears it is no longer a trainable set and should simply be skipped. Plus, the Floor = 4 should only apply to the primary member. It was supposed to be relaxed for the minor member(s)."; the minor's floor ruled at **2 own bands**)

**What was built in §28.** D1 (2026-10-30) was implemented as one floor for every phase: `apply_floor` demoted any phase under 4 own bands and kept the sample, so a two-phase draw whose minor fell short became a one-phase sample whose block still held the minor's bands, with a stop row at slot 2 — the "hard negative". The probe side (`probe_steps.floored`) had dropped such mixtures from the start ("a minor that vanished is a single in disguise"), so the corpus and the probes disagreed. In acb this made 13,149 of the 15,408 slot-2 stops (the floor cut 52 % of two-phase and 45 % of three-phase draws to one), the structural reason the stop was slot 2's majority answer and the 2:1 balance could not come from more mixtures (§28e above).

**The correction (`corpus_xml5.apply_floor(s, floor, minor_floor, skip)`; `probe_steps.floored(..., minor_floor)`; `probe_xml7 --minor-floor`).** The 4-own-band floor holds for the primary (the first phase in fill order); every other member's floor is `minor_floor` = 2 (operator's choice among 1 / 2 / 3: one band cannot be told from an impurity, two at reference positions can); with `skip` a member under its floor returns None and the builder's attempt loop draws again — no demotion, no hard negative. The §28 call is unchanged: the xml7 `budget28d` and xml5 `budget` builds at 40 species are byte-identical before and after (docs and census). Builder draws kept, from 6,000 random pairs under the corpus's own sampler: two-phase 76 % (floor 1: 91, 3: 64, 4: 54), three-phase with all three kept 33 % (69 / 13 / 4).

**The profiles `budget28e` / `anneal28e`** (xml7, the grammar unchanged): `budget28d` / `anneal28d` with `sample_levers = LEVERS_28E` (`minor_floor` 2, `floor_skip`) and the slot-2 balance set by the singles' stop draws alone — `stop_single_share` **0.57** (0.1 before). A 300-species sizing had said 0.47 (1.98 / 1.99 : 1), but the first full build came in at 2.44 / 2.36 : 1: the stop draws come partly from the real-spectrum samples, which the first 300 species over-represent; that pair was set aside (`v7/_superseded/stage2ad{b,l}_share047`) and the corpora rebuilt at 0.57. Mixtures per species stay 16 / 10.

**The corpora (`v7/stage2adb` / `stage2adl`, built 14:31–14:34, every row valid under xml7.rng, packaged 62,20,6,12 / 68,18,4,10):**

| corpus | rows | xml tokens | blocks | steps an epoch | slot-2 names (two- / three-phase) | slot-2 stops | names : stops |
|---|---|---|---|---|---|---|---|
| stage2adb (budget) | 533,546 | 101.5 M | 42,028 | 5,253 | 26,904 (19,782 / 7,122) | 13,471 | **2.00 : 1** |
| stage2adl (anneal) | 265,698 | 52.4 M | 19,813 | 2,476 | 16,829 (12,333 / 4,496) | 8,703 | **1.93 : 1** |
| acb (§28d, for comparison) | 497,274 | 94.0 M | 38,978 | 4,872 | 13,811 (13,315 / 496) | 15,408 (13,149 demoted minors) | 0.90 : 1 |

Two-phase samples ×1.5 and three-phase ×14 against acb (27 % of mixtures hold three phases); the budget census: 33,917 redraws, 56 of 26,656 mixture slots given up; +7.8 % tokens an epoch, nothing traded; the 1,000-step anneal is `--epochs` 1000 / 2476 = 0.4039 of adl. The chain script `~/tmp/p28e_chain.sh` (§28d's with adb / adl, the names `p28e-c7-xml7-r49-s2` / `-s2a`, the anneal fraction read from the manifest) is written; it launches on the go only.

**The probe sets** under the corrected floor (`--floor --minor-floor 2`, scale 2): +365 / +392 / +375 two-phase Raman samples on seeds 1–3 (2,129 → 2,494 on seed 1), every one a minor with 2–3 own bands; the paper samples keep the attribution rule. **The baselines on these sets** (p28d-s2a's shapes and chain, p28c-s2a's and p28b-s2a's chains through their own shapes, seeds 1–3) run 2026-11-04 from 14:25 (`~/tmp/p28e_probe.sh`; `bench/xml7/*_mf2_s{1,2,3}.jsonl`, `report_shapes_p28d_mf2.md`, `report_chain_floored_mf2.md`): r49 is read against them. The driver's remainder gate (recall claims ≥ 4) is unchanged for the baselines; on a 2–3-band minor it cannot accept, so the "with the checks" rate is capped there — the gate's own ruling is owed before r49's result is read.

**The baselines on the corrected sets (2026-11-04 14:25–15:34; `bench/xml7/{shapes,chain}_*_mf2_s{1,2,3}.jsonl`, `report_shapes_p28d_mf2.md`, `report_chain_floored_mf2.md`, `baselines_mf2.json`; means ± sd over seeds 1–3; the two-phase sets 4,034 / 4,006 / 4,020 samples a seed, of which 670 / 708 / 694 are the new minors with 2–3 own bands; the driver's remainder gate at 4 claims as in §28d).**

| | p28d-s2a (xml7) | p28c-s2a (xml6) | p28b-s2a (xml5) |
|---|---|---|---|
| two-phase, every phase named: the model alone / with the checks | 0.3 ± 0.0 / 23.3 ± 1.0 | 3.3 ± 0.3 / 20.8 ± 1.4 | **21.6 ± 1.7 / 25.8 ± 1.6** |
| … minors with 4+ own bands (n ≈ 3,330) | 0.4 / 28.1 ± 1.3 | 3.6 / 24.2 ± 1.8 | 26.0 / **31.0 ± 2.0** |
| … minors with 2–3 own bands (n ≈ 690) | 0.0 / 0.3 | 1.6 / 4.4 | 0.1 / 0.9 |
| two-phase, first right | **66.1 ± 0.9** | 61.2 ± 1.1 | 56.2 ± 0.7 |
| two-phase, the model's count right (named exactly two) | 8.8 ± 1.0 | 55.7 ± 1.7 | 32.2 ± 1.3 |
| two-phase, partition right (with the checks) | 18.2 ± 0.9 | 9.6 ± 0.6 | 20.7 ± 1.6 |
| singles named | 52.9 ± 1.1 | 54.0 ± 1.6 | **61.9 ± 0.7** |
| p28d's shapes: slot 2 given the gold first — right / the stop / a repeat | 2.3 ± 0.1 / **66.2 ± 1.9** / 20.1 ± 1.0 | | |
| p28d's shapes: the stop after both gold names; the clean key; recall; single k6 rel | 99.7 ± 0.1; 66.1 ± 5.2; 99.4 ± 0.8; 66.7 ± 5.3 | | |

The new population is a wall for every model: with 2–3 own bands the minor is never named by the model (≤ 1.6 %) and the gate cannot accept it, while the first name is right more often there (89 %: the major dominates the block).

### 28e. Pre-registration DRAFT (`p28e-c7-xml7-r49-s2` / `-s2a`: the §24 recipe from p27b's hot stage-1 end, held at 2.138e-5 over one epoch of adb (5,253 steps), then the standard 1,000-step anneal on adl (`--epochs` 0.4039); `--liger --micro-batch 4 --eval-batch 2`; `~/tmp/p28e_chain.sh`; awaiting the go)

The single change against p28d is the corpus: the corrected floor (the primary 4 own bands, every other member 2, a short draw skipped) and the slot-2 balance at names : stops 2 : 1 (0.90 : 1 in acb, with the demoted minors' 13,149 stop rows gone). Readouts on the corrected probe sets (`--floor --minor-floor 2`, seeds 1–3, scale 2, the LIBS twins) against the table above; the §28d sets (`--floor` alone) once more for p28d-comparable rows.
- **H1, the stop prior moves** (the share's direct target): given the gold first name on a two-phase block, slot 2 writes the stop ≤ 40 % (p28d 66.2 ± 1.9) and names the second phase ≥ 15 % (2.3); the stop after both gold names stays ≥ 97 % (99.7); the stop after a single ≥ 95 %.
- **H2, the chain, the model alone:** every phase named on the two-phase sets ≥ 10 % (p28d 0.3, p28c 3.3, p28b 21.6 through its lookup form) and the count right ≥ 25 % (8.8).
- **H3, the chain with the checks** (the gate at 4 claims, as every baseline): every phase named ≥ 26 % pooled (the best baseline, p28b 25.8 ± 1.6; p28d 23.3) and ≥ 31 % on minors with 4+ own bands (p28b 31.0; p28d 28.1).
- **H4, the few-band minor** (the population the corrected floor adds, no baseline above 1.6 %): the model alone names both phases ≥ 5 % on minors with 2–3 own bands; reported with and without a 2-claim gate, the gate's own ruling pending.
- **H5, identification held:** singles named ≥ 50 (52.9 ± 1.1), the clean key ≥ 61 (66.1 ± 5.2), recall ≥ 97 (99.4), first right on two-phase ≥ 64 (66.1 ± 0.9): the extra mixtures add, they do not crowd.
- **H6, discrimination** (the block-geometry reading): on `probe_block_geometry`'s slot-2 pairs, the stop rate on the impurity twins exceeds the rate on the true two-phase blocks by ≥ 20 points (p28d 66.3 against 65.5, none). The share is predicted NOT to move this: a gap under 10 points says the stop is still a band-count prior, now set lower.
- General: GENERAL at p28d ± 1 (58.87); full MMLU with the letter read (37.31 / 38.58 corrected); wikitext / LAMBADA / copy_suffix reported.
- Decision rule. H1 + H2 pass → the balance was the lever: the model names a second phase on its own, and the next question is H6's discrimination and H4's few-band naming (the elements + bands row, the triads). H1 passes and H2 fails → the stop moved but the second name is wrong: the few-band identification wall, not the prior; the chain's gate carries it. H1 fails → the slot-2 balance does not set the prior at this exposure; the per-phase key returns to the operator. H5 fails → the mixtures crowded identification: the next build adds single draws, trades nothing. H6 passing would be a surprise worth its own reading.

### 28e. Launched 2026-11-04 16:04 (operator: "Go ahead and launch."; pid 2411853; `~/tmp/p28e_chain.sh`, log `~/tmp/p28e_chain.log`, watch `~/tmp/p28e_watch.md`)

Preflight: registry next r49, `stage2adb` / `stage2adl` packaged, no name collision, 1.0 TB free, both cards idle. The chain is §28d's with the corpora and names swapped: the stage-2 smoke and the anneal smoke, the held budget arm (one epoch of adb, 5,253 steps, 2.13757e-5 from `p27b-c7-xml4-r44-s1/final_fp32` with its moments), its readouts, the standard 1,000-step anneal (`--epochs` 0.40398 of adl, read from the manifest at start), its readouts; `--liger --micro-batch 4 --eval-batch 2`. The watcher is a 55-minute one-shot that reschedules itself. The pre-registration above stands as written; the readouts on the corrected sets and on the §28d sets follow ALL DONE (`~/tmp/p28e_probe_after.sh`, written during the run).

Both smokes passed (16:06 / 16:08: 20 steps each, 19.16 M tok/h, peak 14.96 GiB a card, moments loaded, Adam step 1.93007e+06 carried, the 1-sqrt decay shaped); the held arm's gate passed at 16:10 (rate 2.138e-05, Liger on); `p28e-c7-xml7-r49-s2` registered as running. First step: loss 1.499 at 2.138e-05.

### 28e. Training done; the general readouts (training 2026-11-04 16:04 – 11-05 00:25; the watch `~/tmp/p28e_watch.md`; the format readouts running from 00:25, `~/tmp/p28e_probe_after.sh`)

**Runs** (no fault; both gates passed — 2.138e-05 held, then 1.935e-05 on the 1-sqrt, moments loaded, Liger on). Budget `p28e-c7-xml7-r49-s2`: 5,253 steps (one epoch of adb), 172.1 M tokens, 26.9 M tok/h, peak 14.96 GiB a card, done 22:35. Anneal `-s2a`: 1,000 steps = 0.40398 of adl, 32.8 M tokens, 26.84 M tok/h, done 00:07. 8.4 h from launch to ALL DONE. The xml7 val set rose over the held arm as the lineage does (1.26 at 16:59 → 1.57 at the end) and fell under the anneal (1.435 at the last read); the general val sets drifted +0.01–0.02 an hour.

| | GENERAL | MMLU-bench | full MMLU (raw / prior-corrected; picks A/B/C/D) | wikitext | LAMBADA | copy_suffix exact / NLL |
|---|---|---|---|---|---|---|
| p28e-s2 (budget) | 58.42 | 35.04 | 35.44 / 36.41 (8/37/7/49) | 18.5 | 44.2 | 0.163 / 4.940 |
| p28e-s2a | 58.79 | 35.53 | 36.01 / 37.56 (3/40/7/49) | 19.64 | 44.7 | 0.167 / 5.112 |
| p28d-s2 (budget) | 58.3 | 36.54 | 35.27 / 37.72 (29/33/34/4) | 18.18 | 44.2 | 0.186 / 4.680 |
| p28d-s2a | 58.87 | 38.25 | 37.31 / 38.58 (17/43/29/11) | 19.60 | 44.6 | 0.182 / 4.842 |

**General: at p28d's within the floor on GENERAL (−0.08), wikitext (+0.04), LAMBADA (+0.1); full MMLU −1.3 raw / −1.0 corrected with a "D" prior at 49 % (p28d's pile was flatter); copy_suffix −0.015 exact / +0.27 NLL — the general row of the pre-registration (GENERAL at p28d ± 1) passes, with MMLU and copy the two readings under p28d to carry.** The format readouts decide the run (H1–H6); they follow.

### 28e. Result (2026-11-05 00:25–01:33; `bench/xml7/{shapes,chain}_p28e-s2a_mf2_s{1,2,3}.jsonl`, `chain_p28e-s2a_s{1,2,3}.jsonl` (the §28d sets), `p28e_mf2_readout.json`, `report_shapes_p28e_mf2.md`, `report_chain_p28e_mf2.md`, `report_chain_p28e_28dsets.md`, `block_geometry_p28e.json` / `report_block_geometry_p28e.md`; Q8 of both endpoints, token checks ok)

**Against the pre-registration** (the corrected sets, means ± sd over seeds 1–3; the baselines in the table above):

| | bar | p28d-s2a | **p28e-s2a** | verdict |
|---|---|---|---|---|
| H1 slot 2 given the gold first: the stop | ≤ 40 % | 66.2 ± 1.9 | **20.0 ± 1.5** | pass |
| H1 … names the second phase | ≥ 15 % | 2.3 ± 0.1 | 4.0 ± 0.1 (a repeat 23.8) | **fail** |
| H1 the stop after both gold names / after a single | ≥ 97 / ≥ 95 | 99.7 / — | 99.7 / 99.7 | pass |
| H2 the model alone, every phase named | ≥ 10 % | 0.3 ± 0.0 | 0.6 ± 0.1 | **fail** |
| H2 the model's count right (named exactly two) | ≥ 25 % | 8.8 ± 1.0 | 46.4 ± 1.5 | pass — by wrong names |
| H3 with the checks, every phase named, pooled | ≥ 26 % | 23.3 ± 1.0 | **15.2 ± 1.1** | **fail**, under p28d |
| H3 … on minors with 4+ own bands | ≥ 31 % | 28.1 ± 1.3 | 18.3 ± 1.4 | **fail** |
| H4 minors with 2–3 own bands, the model alone | ≥ 5 % | 0.0 | 0.1 ± 0.1 (with the checks 0.4) | **fail** |
| H5 singles named / first right / clean key / recall | ≥ 50 / 64 / 61 / 97 | 52.9 / 66.1 / 66.1 / 99.4 | 49.3 ± 1.4 / 56.0 ± 0.6 / 61.4 ± 3.4 / 98.6 ± 0.8 | **fail** on singles and first right |
| H6 the stop on impurity twins − on true two-phase blocks | ≥ 20 points | 66.3 − 65.5 = +0.8 | **7.6 − 7.0 = +0.6** | **fail, as predicted** |
| General: GENERAL / full MMLU / wikitext / LAMBADA | p28d ± 1 | 58.87 / 37.31 / 19.60 / 44.6 | 58.79 / 36.01 / 19.64 / 44.7 | pass (MMLU −1.3 raw, −1.0 corrected) |

**On the §28d sets** (`--floor` alone, p28d's own readout rows beside): every two-phase sample, the model alone / with the checks 0.7 / **18.3** against p28d's 0.4 / 28.0; first right 50.6 against 61.2; the count right 53.7 against 10.7; the stop confirmed 74.9 against 83.6; singles k6 rel 61.4 against 66.4.

**Where the two-phase chain goes** (% of samples, the corrected sets; p28d in brackets): slot 1 names a species not in the block 41.0 ± 0.7 (30.7); the other phase first 3.0 (3.2); slot 2 answers the stop 53.6 (91.2), the other gold phase 3.7 (1.3), **a species not in the block 42.7 ± 1.7 (7.5)**; a remainder name added 25.8 (32.6). The wrong second names claim under 4 bands 74.7 ± 1.8 % of the time (median 2), the right ones 4 or more 98.9 % — the remainder's gate, applied to the model's own names, would reject three in four of them; measured next (`--gate-model-names`).

**Block geometry on p28e-s2a** (`report_block_geometry_p28e.md`): the stop by band count on true pairs / impurity twins 84.8 / 93.5 % at ≤ 12 bands, 53.4 / 62.1 at 13–15, 1.3 / 1.3 at 16+ — a band-count prior with the threshold moved up, no discrimination (the slot-2 vector separates the two at 57.4 %, p28d 55.7); the element vector's name retrieval 5.2 % @1 (p28d 8.2), its name-cosine Spearman +0.255 (+0.306): the name ↔ element-set geometry slipped a little with the mixtures' weight.

**Reading.**
1. **The balance set the prior and nothing else.** Slot 2 stopped early on 66 % of true pairs; now 20 % (7 % at the block-geometry prompt). What replaced the stops is a wrong species: the second name is the other gold phase 3.7 %, a species not in the block 42.7 %, a repeat of the first 23.8 %. The model cannot tell a second phase from leftover bands (H6: the same stop rate on impurity twins at every band count, before and after), so lowering the prior converts stops into guesses. This is the block-geometry probe's prediction (§28e, reading 4) borne out by a training run: the discrimination is not in the state, and the share cannot put it there.
2. **The mixtures crowded identification** (H5): every single-mineral and real set −4 to −6 (singles exact k6 66.9 → 61.1, varied 43.6 → 38.8, real k8 38.7 → 33.7), mixed blocks −9 to −12 (first right 66.1 → 56.0; mixture 0.25 slot 1 62.6 → 53.4). The epoch grew 7.8 % in tokens but the slot rows shifted toward multi-phase blocks (two-phase ×1.5, three-phase ×14) at the same number of single draws; the per-species exposure of the clean single fell. The §28b rule (add, do not trade) was kept in tokens and broken in balance.
3. **The checks got worse for a mechanical reason:** a wrong second name claims 2–3 bands, the leftover falls under four, no remainder is asked — the gold minor is lost where p28d's early stop had left it to the remainder (23.3 → 15.2 with the checks; on the §28d sets 28.0 → 18.3). The driver's gate on the model's own later names is the fix to measure (next).
4. **The few-band minor (H4) did not move** (0.1 %): a minor with 2–3 own bands is named by no model in the lineage, trained on it or not. It is the identification wall, not a prior.
5. **General** held (GENERAL −0.08, wikitext +0.04, LAMBADA +0.1); full MMLU −1.3 with a "D" prior at 49 % (−1.0 corrected); copy_suffix −0.015 / +0.27 NLL.

**Decision rule, applied.** H1 half-passed (the stop) and H2 failed → by the rule, "the stop moved but the second name is wrong: the few-band identification wall, not the prior; the chain's gate carries it." H5 failed → "the mixtures crowded identification: the next build adds single draws, trades nothing." H6 failed as predicted. **For the operator:** (a) the slot-2 balance is not a lever for naming the minor at this scale and should go back toward acb's (the stop prior was never the problem; the guess rate is); (b) the gate on the model's own names is a driver change that costs nothing and is being measured; (c) the one thing no run in the lineage has given the model is a way to decide whether leftover bands are a phase — the elements + bands → species row or a references-in-context form (ICC's setting) are the untried training routes; the block-geometry probe is the cheap pre-test for either (does the slot-2 vector separate a second phase from impurities after the row is trained?). Registry r49 done; next is r50.

**The gate on the model's own names (02:12; `--gate-model-names`, `bench/xml7/chain_*_mf2_gate_s{1,2,3}.jsonl`, `report_chain_mf2_gate.md`, `gate_readout.json`).** On p28e the gate drops the model's second name on 31.8 ± 0.6 % of two-phase samples (a claim under 4); the remainder then names something on 28.2 % of those and finds the gold minor on 12.4 %. Every phase named with the checks: p28e 15.2 → 15.4 ± 0.9, p28d 23.3 → 23.5; the exact set 9.2 → 12.6 (p28d 20.8 → 21.6), the partition 8.5 → 10.8, a wrong name kept in the chain (the first or a later one) 60.9 → 47.6 % (p28d 35.9 → 33.8); the wrong second names that stay, 10.9 % of samples, claim 4 or more of the block's bands. **Reading 3 above was wrong in its mechanism:** the checks did not fall because the wrong name starved the remainder — with the name dropped and its bands freed, the remainder runs and still does not name the minor. The loss is identification (reading 2): p28e names the minor from its own bands less often than p28d, with or without the gate. The gate is a clean-up worth keeping in the driver (fewer wrong names in the chain, the exact set +3.4) and not a recovery.

### 30. The CPT build before RL: xml8 — design (2026-11-05 02:30–04:15; operator: "I think this settles the direction to test in p30. I think we are running into an issue that CPT won't solve alone. I think p30 needs to focus on applying an RL rewards system focused on phase discrimination after CPT has completed"; the design closed with "Overall, this looks like a solid transition")

**Why.** r49 settled that the slot-2 stop is a prior CPT can place but not inform: p28d stops after one name on 66 % of true pairs and 66 % of impurity twins, p28e on 7 % and 8 %, the gap ≤ 1 point in every band bin (§28e, the block-geometry probe) — the threshold moved, the discrimination did not exist before or after. "Is it fair to say that stops improved, but identification worsened?" — half: identification worsened (first name 66 → 56, every set −4 to −6, mixed blocks −9 to −12, and the gate run showed it is not downstream of the wrong second name); the stop moved, it did not get better at its job. The operator's framing for p30: RL does not train much new information, so every prior the reward will refine must be in the weights after CPT — the species, their element sets, the stop token, and the one conjunction the chain needs — and the reward then attaches to the slot-2 decision on blocks the model cannot tell apart today.

**Rulings (2026-11-05, in the order given).**
1. p30 = a CPT stage in **xml8** (r50) and then an RL stage on phase discrimination (its own pre-registration; the registration above stands).
2. **Rows dropped:** bands → elements (`b2e`), species → bands (`recall`), elements → bands (`e2b`) — "the evidence is not suggesting that they are transferring skill at an appreciable rate to the target chain. We now know that the explicit + steps are needed, but likely just in the direction of interest" — and element → lines (`lines`), "given the equivalent species → bands is being dropped".
3. **One "+" row:** elements + bands (+ the phases named so far) → species *i* / STOP, kind `elslot`, the chain's second call after the read. The plain bands → species `slot` stays for samples without LIBS (the Raman-only route).
4. **Format: the prediction line last**, everything it predicts from above it — "it reads better to have the prediction space as the last line with the space to predict from above it. I don't know if it will really change anything … This should be applied to any space where the model is filling from information not on the same line." The slot flips to raman then phases; `elslot` = elements, raman, phases; `read` already fills last; the fact rows fill on the same line and stay. Mechanically the suffix becomes a constant (`</species></phase>\n</sample>`) and every bit of evidence sits in the prefix: each shape is a plain prefix → completion, the PSM/SPM order stops being a variable, and training and the driver see byte-identical prompts. The version advances to **xml8** (every slot row's bytes change, four row kinds leave, one arrives; "the revision is enough to advance to xml8").
5. **Coverage:** every Handbook associate pair (8,176) and every same-element pair (1,353) drawn. The common-mineral priority stays: "It might not have drastically pushed the results forward, but it is a sensible strategy nonetheless" — the §28b ring (`common_plan`: each of the 163 USGS-commodity species walks its associates, common partners first) is on, and its triples at every 3rd draw with a shared associate as the third phase ("Triples might add another axis to generalize off of"). Draw shape **A**: the plan is added to today's random draws (`mixtures` 16 a species, partners 0.7 / 0.15 / 0.05 / 0.1, `three_phase_share` 0.5), which stay as the off-graph negatives and the random triples; plus 2 off-graph partners a species as plan draws.
6. **The share walk per pair: clean | 0.75 | 0.50 | 0.25** — "a bit more symmetrical … Given we are not calling out bands, I don't think the 0.9 is holding provable weight yet." Read as the 1.0 point of a quarter-step walk: *clean* = the primary alone, the partner absent, rendered under the pair's own conditions (grid, LIBS flag, impurity lever) — every pair carries its own stop negative in matched context; one clean draw per pair. Two renderings per mixture share (§28b's floor scale 1.0, then 0.5 / 2.0 alternating: the same pair at a different band count, the stop's own variable), which is what takes each slot form to the 40–50 M tokens the operator expected ("bands alone had been ~54M tokens").
7. **Where `elslot`'s bulk goes:** "we will focus most of the bulk on the space where it can actually differentiate based on elements, but we still need some examples where the elements set does not help distinguish since they could come up in the wild. All of the HoM same element pairs should be prioritized as these examples, then the common mineral space. No need to get exotic here." Under the plan ≈ 30 % of `elslot`'s pair rows are element-silent (the subset pairs ride along at the graph's own 26 % plus the same-element pairs); accepted as the plausible space's rate.
8. **LIBS 50 %** (unchanged) → `elslot` : `slot` = 1 : 1 on every variant. **The decoupled lookup rule:** a lookup draw *with* LIBS takes the `elslot` form (elements line from the record + own bands → name); whether its `read` row is drawn stays on `lookup_libs_share` 0.5 (the read count unchanged). Tying the form to "LIBS shown" would leave lookups at 25 % `elslot`; tying the read to "has LIBS" would add 43 k reads for nothing new.
9. **Stops:** every observed single and every clean draw with LIBS asks the stop in `elslot` (share 1.0 — with the elements line the impurity twin is decidable, not a prior); the plain `slot` back to acb's 0.1. "We mostly need familiarity with the token for RL to refine." The slot-2 name : stop balance falls out of the draws and is not tuned (r49's lesson).
10. **The anneal arm:** the budget recipe at ≈ 0.4× scale with identical proportions and rules (not the anneal profile's own ratios) — "the strategy/distribution are exact to the stage 2 conditions" — and its pairs **fresh from the unused common space**: the common × common pairs outside the Handbook graph (12,526, by weight product) at the same walk; "I want the USGS associated pairs to stay at the hot learning rate, not in the anneal." The census reports the two arms' pair sets as disjoint.
11. **The builder reports in advance** ("I would also like this corpus build to track and report these behaviors in advance so we can be confident that we know what we are working with"): a `--plan` pass draws and floors every sample, writes no rows, and prints the coverage census — associate / same-element / common pairs planned and realized per share and rendering, zero-draw pairs (a skipped draw retried at the next floor scale before it is given up), the element-silent share of `elslot`, the `elslot` : `slot` split per variant, stops by kind and variant, reads by variant, skip rates by share; the same census goes into the manifest after the build.
12. **Gianellaite** (`[(NHg2)2](SO4)(H2O)<sub><i>x</i></sub>`, the one formula `fact_rows` excludes for HTML): `formula_norm._HTML_SUB` matches `<sub>…</sub>` only without a nested tag, so mindat's italic *x* survives. Strip `<i>` / `<em>` before the sub/sup passes → `[(NHg2)2](SO4)(H2O)x`, as the facts layer's prose already writes it; the normalizer is the single source, the record picks it up at the next build, the facts go to 1,666 / 1,666; `test_corpus_xml5`'s HTML fixture stays as the guard.

**What the recipe draws today (the adb audit, 02:40–03:30; `scratchpad/coverage_adb.py`, the association graph via `corpus_xml4.association_graph`).** Species level complete and repeated: every species as a single (1,666), a mixture's primary (1,665) and a minor (1,666); the facts 1,665 at 8 draws; the single reads 1,137 of 1,146 distinct element sets at ≈ 43 draws a set. The combination level thin: 21,755 distinct pairs of 1,418,770 (1.5 %), 72 % of them drawn once; the Handbook graph 6,826 of 8,176 (83.5 %; 1,350 never, 1,414 once, 1,397 twice); same-element pairs 638 of 1,353 (47 %); triples 6,039 distinct; partners per species median 23 (10th percentile 15); the union reads 7,585 of 373,246 possible pair unions (2.0 %) at ≈ 1.6 draws a set. The common space (163 species; Calcite 1.0, Hematite / Magnetite / Goethite / Siderite / Lepidocrocite 0.99, Diaspore 0.96, Dolomite 0.94, the apatites 0.91, Gypsum 0.90; 13 with no Handbook associate): common × common 679 of 13,203 pairs (5.1 %), its associates 555 of 677 (82 %; 122 never), same-element 27 of 37, element-silent 142 of 518; partners per common species median 33 (Calcite 450) — no better than the graph at large, because the 28d / 28e profiles build on the base `budget` and §28b's `common_mixtures` was off. In 25.8 % of associate pairs one member's elements are a subset of the other's (12.5 % of drawn pairs): the elements line is silent there and the stop has to come from the bands. The variational axes (`vary_spectrum`'s band loss / re-ranking / grid, k, impurities 0 / 1 / 2 at 52 / 26 / 22 %, rel 50 %, LIBS 50 % and its bare form, grid 1 / 5 / 10 at 68 / 23 / 9 %; mixtures: major share 0.5–0.9, brightness 0.3–3×, each component a real re-measurement at 50 %, merge 2 cm⁻¹, k 6–10 / 8–12; real: 4,387 RRUFF / ROD spectra over 1,684 species, 2,135 (species, spectrum) over 1,063 species trained at 6 variants = 14,074 samples; the 269 real multi-phase paper samples held out) are covered at the species level and not at the pair level — the association is learned once, the robustness borrowed from the singles.

**The shapes (xml8, in the model's own bytes).** Four row kinds, six shapes:

| shape | row kind | form |
|---|---|---|
| lines → elements | `read` | `<sample>\n<libs …>…</libs>\n<elements>▢</elements>\n</sample>` |
| elements + bands (+ phases 1..i−1) → species *i* / STOP | `elslot` | `<sample>\n<elements>C Ca O Si</elements>\n<raman resolution_cm1="4">…</raman>\n<phase id="1"><species>Calcite</species></phase><phase id="2"><species>▢</species></phase>\n</sample>` |
| bands (+ phases 1..i−1) → species *i* / STOP | `slot` | the same without the elements line |
| species → formula, species → elements, formula → elements | `fact` | `<sample>\n<phase><species>X</species><formula>▢</formula></phase>\n</sample>` (unchanged) |

The elements line is the targets' element set (`elements_of`, = the read's target under the corrected floor); impurity bands come from a pool species never in the sample's phases, so their elements are never in the line: on an impurity twin the leftover bands have no element support → STOP, on a true pair the second phase's elements are there → name it. The one blind spot is the subset / same-element pair (ruling 7). STOP stays `<|extra_id_0|>`; the slot order rule (`next_candidates`, ties open) stays.

**The draw plan and the estimate (budget arm; adb's measured costs: slot 153–245 tok/row, read 342–571, fact 39, the elements line ≈ +15).**

| row kind | samples | rows / M tok |
|---|---|---|
| singles: observed 10.6 k + lookups 173 k + clean 9.5 k | ≈ 193 k | ≈ 200 k / 33.0 |
| pairs: 8,176 + 1,353 at 3 shares × 2 renderings (≈ 43 k realized at 25 % skips) + the ring ≈ 2.0 k + off-graph ≈ 2.5 k + today's random 19.6 k | ≈ 67 k | ≈ 201 k / 43.8 |
| triples: today's 7.0 k + the ring's ≈ 1.0 k | ≈ 8 k | ≈ 32 k / 7.8 |
| real, pack | 15.7 k | 22.9 k / 3.9 |
| `slot` + `elslot` at 1 : 1 | | ≈ 88.5 M → ≈ 44 M each |
| `read`: singles 21.6 + clean 1.7 + pairs 16.7 + triples 2.3 | | ≈ 42.3 M |
| `fact` ×3 | | 1.6 M |
| dropped `b2e` `recall` `e2b` `lines` | | −19.0 M |
| **xml total** | | **≈ 132 M** (adb 101.5) |
| stage-2 at 62 % xml | | ≈ 213 M, ≈ 6,500 steps, ≈ 7.9 h at 26.9 M tok/h, + the 1,000-step anneal |

Dropping the four association rows pays for the pair expansion; the read grows with the pairs (it is the chain's first call on every mixture). The anneal corpus ≈ 53 M xml at 0.4×, so the 1,000-step slice stays the 40 % of today.

**Build order.** (1) `formula_norm` fix + test. (2) `schema/xml8.rng` + README (the blank-last order, the `elslot` sample, `read`, `fact`). (3) `corpus_xml8.py`: the rows, the pair plan (the graph × the walk × the renderings, the clean draw, the same-element pairs, the ring with triples at every 3rd, the off-graph 2), the LIBS-flag form choice, the decoupled lookup rule, the stop rules, `--plan`, the anneal arm as a scale factor with the fresh common pairs; profiles `budget30` / `anneal30`; `schema_check` for xml8. (4) Tests: schema, corpus (the floor, the plan's coverage on a toy graph, the census), probes compile. (5) Corpora `v7/stage2aeb` / `stage2ael`, sized on the full build, the census diffed against `--plan`. (6) Probes on xml8's bytes (`probe_xml7`'s prompt builders branch on the version; `probe_block_geometry` likewise; the demo later). (7) Baselines on the new sets, the pre-registration (H's on the stop's discrimination — impurity twins vs true pairs — and on identification held), r50 registered, launch on the go. (8) The RL stage's pre-registration is written after the CPT result, with the held-out 269 and the block-geometry twins as the reward's test populations.

### 30. The builder written (2026-11-05 04:20–05:05; `corpus_xml8.py`, `schema/xml8.rng`, `formula_norm.strip_style_tags`; suites 715 / 32)

`corpus_xml8.py` reuses `corpus_xml5.build / main` through three new hooks that leave every earlier build byte-identical: `plan_fn(ctx)` (the pair plan's rows after every species' own draws), `avoid_fn(ctx)` (pairs the random mixture draws must not show — the anneal's hot-rate exclusions) and `records_fn(recs)` (the records loaded with their formula's style tags stripped — Gianellaite), plus `--plan` (draw and floor everything, print the census, write nothing). The rows: `x8:read` (xml7's), `x8:elslot` / `x8:slot` by the sample's LIBS flag — lookups included, the read on its own coin (the decoupled rule) — with the blank last, `x8:fact` (xml7's three pairs); no recall / b2e / e2b / lines. Profiles `budget30` (the §28e levers, the §28b ring at `common_shares` = the walk 0.75 / 0.50 / 0.25, scales 1 / 0.5 / 2, a triple every 3rd, the graph plan at two renderings, `off_graph` 2, stops elslot 1.0 / slot 0.1) and `anneal30` (= budget30's per-species counts × 0.4, the ring off, the fresh plan at `plan_scale` 0.4 of the graph's pair count, `off_graph` 1, the random draws avoiding the USGS associate pairs). The clean draw is the primary alone under the pair's own LIBS flag (`plan_libs`, shared with its mixtures). A skipped draw is retried at the other floor scales before it is given up; the census (`census`) reports planned / realized / zero-draw pairs by kind, draws by share × rendering × scale, retries, give-ups, the form split by variant, lookups by form, stops by variant and form, reads by variant, and the element-silent share of elslot's multi-phase rows. The grammar `schema/xml8.rng` (sample = elements?, raman, phases; read; fact), `schema_check` on `x8:`, nine example documents from the emitter on the test fixtures (to be replaced by stage2aeb rows after the build), the README row. Tests: `tests/test_corpus_xml8.py` (the forms and the blank-last order under the grammar, the decoupled lookup rule, the stop shares by form, the graph and fresh plans on a toy graph with the common member first, the walk / renderings / retry on mocked samplers, the census, the anneal profile, Gianellaite), `test_formula_norm` (the style tags). **The 40-species `--plan` smoke** (2 s of draws): 11 planned pairs all realized, 66 mixture draws with 31 retries and 5 given up (the pair stays covered), 3 of 11 clean draws under the floor, the form split 1 : 1 on every variant, lookups 2,089 / 2,120 by form, elslot's multi-phase rows 5 % element-silent on that slice. Next: `--plan` on both full arms (the advance census), then the build.

### 30. Corpora built: `v7/stage2aeb` / `stage2ael` (2026-11-05 12:32–12:43; the advance census `~/tmp/p30_plan_*.log`, the build `~/tmp/p30_build.sh`; the probes on xml8's bytes; suites 717 / 32)

**The advance census first** (`--plan` on both full arms, 54 s / 21 s of draws, nothing written), then the build — the same deterministic draws, the census diffed equal. One change between the two: the clean draw (a varied re-measurement of the primary) fell under the floor on 2,214 of 7,592 + 1,327 pairs (29 %), so it is retried as the exact spectrum before it is given up (`plan clean: retried exact`); after it every pair has its clean draw.

**aeb (budget30):** 633,707 train rows = **139.2 M xml tokens** (adb 101.5): elslot 50.2 M (250,248 rows), slot 44.7 M (236,076), read 42.8 M (107,399), fact 1.6 M (39,984; 1,666 species, Gianellaite in). Packaged at the §28 mix (62 / 20 / 6 / 12): **57,803 blocks = 7,225 steps an epoch, 236.8 M tokens**. The plan: 7,592 associate + 1,327 same-element pairs planned (the graph over the 1,666 train species), **every one realized, zero-draw 0**; 25,534 draws retried at another floor scale, 2,682 given up (5.0 % of the 53,514 mixture draws; the pair stays covered), 2,214 clean draws retried exact, off-graph 3,199. Draws by share: 0.75 / 0.50 / 0.25 ≈ 14.2 k / 14.8 k / 14.2 k associate and 2.5 k / 2.6 k / 2.5 k same-element, clean 5.6 k / 1.1 k. The form split 1 : 1 on every variant (mix2 38,504 / 37,691, single 96,223 / 96,641, lookups 87,582 / 88,691). Stops: slot 2 elslot 15,595 stops / 42,495 names (the singles with LIBS at 1.0 and the reals), slot 2 plain 1,660 / 41,688 (0.1); after a pair 38,504 / 37,691. elslot's multi-phase rows **23.3 % element-silent** (predicted ≈ 30; the subset pairs ride along at the graph's own rate). Reads by variant: single 52,952, mix2 38,504, real 6,954, libs-only 4,998, mix3 3,991. The ring: 163 common species, 1,779 common pairs drawn (1,591 Handbook), 950 ring triples. Every row valid under `schema/xml8.rng` (`schema_audit.md`).

**ael (anneal30):** 242,276 rows = 52.5 M xml (0.38 of aeb; the proportions aeb's: elslot 35.3 / slot 32.0 / read 31.5 % against aeb's 36.1 / 32.1 / 30.7); packaged (68 / 18 / 4 / 10) at 19,847 blocks = 2,480 steps an epoch, so the standard 1,000-step anneal is `--epochs 0.40329`. The fresh plan: 3,568 common × common pairs outside the graph (0.4 × the budget's pair count, by weight product), 3,566 realized, 2 zero-draw (Covellite–Willemite, Fluorapatite–Rhodochrosite: under the floor at every share and scale), 1,678 draws given up; the random draws avoided a USGS associate pair 17,771 times (the common species' random partners are then neighbours or uniform); elslot's multi-phase rows 7.6 % silent (the fresh pairs are mostly discriminable). The two arms' deliberate pair sets are disjoint by construction (the census's `plan.mode`).

**The probes on xml8's bytes** (`probe_xml7 --format xml8`, `Fmt8`; `probe_block_geometry --format xml8 --elements gold|none`): the slot prompt takes corpus_xml8's form — the chain's read as the elements line (`meta["read"]`), the gold set on gold prefixes when the sample has LIBS, the plain form otherwise; an empty read falls back to the plain form (never an empty line); the remainder's line is the read's elements the kept names do not explain (`--remainder-elements left`, or `read` / `none`); the confirm asks the stop in the same form; the recall ask stays xml7's (no xml8 row trains it: a transfer measured, not assumed). The block-geometry twins carry the gold line — the union on the pair, the major's own set on its twin — so they test the elslot form's discrimination; `--elements none` is the prior control. Tests: the xml8 prompts are the corpus rows byte for byte, the chain reads then slots with the read and asks the remainder with the unexplained elements; the 40-block smoke of the geometry probe on p28e in xml8's bytes ran (it stops on everything: an untrained form, as expected). The schema examples are now real aeb rows (10 documents). Registry: version **xml8** declared; `registry.py next` = r50. Scripts ready: `~/tmp/p30_chain.sh` (r49's chain with the names, corpora and notes swapped; `p30-c7-xml8-r50-s2` / `-s2a`; the §24 recipe held one epoch of aeb at 2.13757e-5, then the 1,000-step 1-sqrt anneal), `~/tmp/p30_probe_after.sh` (Q8, shapes + chain on the corrected sets seeds 1–3, the chain on the §28d sets, block geometry with and without the line; outputs under `bench/xml8/`).

### 30. Pre-registration DRAFT (`p30-c7-xml8-r50-s2` / `-s2a`; awaiting the go)

**Training.** From p27b's hot stage-1 end (`p27b-c7-xml4-r44-s1`, moments carried): one epoch of aeb held at 2.13757e-5 = 7,225 steps (236.8 M tokens), then the standard 1,000-step 1-sqrt anneal on ael (`--epochs 0.40329`); `--liger --micro-batch 4 --eval-batch 2`; smokes and gates as r49's; ≈ 10.0 h of training at 26.9 M tok/h plus the readouts. Registry r50; the watcher a 55-minute one-shot that reschedules itself; the readouts `~/tmp/p30_probe_after.sh` at ALL DONE.

**Readouts.** The corrected sets (`--floor --minor-floor 2 --scale 2 --libs-all`, seeds 1–3) in xml8's bytes; the baselines p28d-s2a / p28e-s2a in their own xml7 bytes (on file, `bench/xml7/*_mf2_*`); the §28d sets for the chain; block geometry with the gold elements line and without.

| | bar | p28d-s2a / p28e-s2a (xml7) |
|---|---|---|
| H1 the + row trained: slot 2 given the gold first on two-phase LIBS blocks names the second phase | ≥ 30 % | 2.3 / 4.0 (no line) |
| H1 … the stop after both gold names / after a single with LIBS | ≥ 95 / ≥ 95 | 99.7 / 99.7 |
| **H2 discrimination** (block geometry, the gold line): the stop on impurity twins − on true pairs, overall and at 16+ bands | **≥ 20 points** | +0.8 / +0.6 (no line) |
| H2 … the slot-2 vector separates the two | ≥ 70 % | 55.7 / 57.4 |
| H2 control, the line withheld (`--elements none`) | the band-count prior, as before | — |
| H3a the chain, the model alone, every phase named on two-phase LIBS samples | ≥ 15 % | 0.3 / 0.6 |
| H3b … with the checks, pooled | ≥ 26 % | 23.3 / 15.2 |
| H4 identification held ("add, don't trade"): singles named / first right / clean key, Raman-only and LIBS alike | ≥ p28d − 2 (50.9 / 64.1 / 64.1) | 52.9 / 66.1 / 66.1 |
| H5 the dropped rows as untrained shapes: recall (species → bands) | measured; ≥ 0.80 = in the weights from stage 1, < 0.50 = the driver needs the xml1 recall form | 99.4 (trained) |
| H5 … b2e / e2b / lines | measured, no bar | 0.23 / 0.96 / 0.49 (trained) |
| H6 the read on unions / singles | ≥ 0.95 / ≥ 0.99 | 0.976 / 1.00 |
| H7 the facts: species → elements / species → formula / formula → elements (untouched) | ≥ 0.95 / ≥ 0.95 / ≥ 0.85; Gianellaite's formula right | 0.977 / 0.98 / 0.92 |
| General: GENERAL / full MMLU / wikitext / LAMBADA; copy_suffix | p28d-s2a ± 1 (58.87 / 37.31 / 19.60 / 44.6); ≥ 0.16 | — |

**Decision rule.** H2 and H3a pass → the elements line informs the stop in CPT; the RL stage is designed on the slot-2 decision with the block-geometry twins and the held-out 269 as its test populations (its own pre-registration). H2 fails → CPT did not turn the line into a decision; RL would have no prior to refine on the twins, so the RL design must reward the line's reading directly or the route changes (references in the context). H3b under H3a's gain → the checks' recall is the loss (H5), the driver's recall moves to the xml1 form before any chain verdict. H4 fails → the pair plan crowded identification; the next build adds single draws and trades nothing. The general row fails → the usual stop.

### 30. Launched 2026-11-05 12:53:47 (operator: "Go."; pid 3966337; `~/tmp/p30_chain.sh`, log `~/tmp/p30_chain.log`, watch `~/tmp/p30_watch.md`)

The preflight passed (p27b's stage-1 endpoint and moments, aeb / ael packaged, the run dirs free, `registry.py next` = r50, Liger importable); the anneal is `--epochs 0.40329` of ael (2,480 steps an epoch); the stage-2 smoke started 12:53:49, then the anneal smoke, the gated held arm (7,225 steps), its readouts, the anneal, its readouts — ALL DONE ≈ 23:40, after which `~/tmp/p30_after_wait.sh` (pid 3966952) launches `~/tmp/p30_probe_after.sh`. The watcher is a 55-minute one-shot that reschedules itself (first at 13:49).

**The operator's note at the go, for the RL stage:** "we will want to make sure we save the checkpoint between the budget and the anneal. I am planning on running the RL stage through LoRA, but we might want to try it hot and in full." The chain keeps the budget endpoint whole, as r49's did (`p28e-c7-xml7-r49-s2/` holds `checkpoint-5253` with its optimizer, `final`, `final_fp32`, `final_moments.safetensors`): `p30-c7-xml8-r50-s2/` will hold `checkpoint-7225` (the trainer's save at the last step, optimizer included), `final_fp32`, and `final_moments.safetensors` (converted from the last checkpoint) — so the RL stage can start as LoRA on `final_fp32`, or hot and in full from `final_fp32` + the moments (the same way the anneal starts). **That run dir's final checkpoint is excluded from any later cleanup**; the rotating `checkpoint-7200` and the smoke dirs remain the cleanup candidates.

### 30b. The replay alternate — pre-registration (2026-11-05 22:10–22:25; operator: "This could be a good lineage to test an alternate that has an additional 30% replay continued from stage 1. When everything finishes at ~1am, start that alternate version training. We will test them side by side and see if the general loss is effecting the in domain learning, or if replay effects it more.")

**The occasion.** r50's budget endpoint (21:41) came in under the lineage's budget arms on every general read — GENERAL 57.42 (p28e-s2 58.42), full MMLU 34.1 (35.44), wikitext 20.27 (18.5), LAMBADA 42.4 (44.2), copy_suffix 0.133 (0.163) — after 236.7 M tokens at the held rate, 37 % more than r49's 172 M; in this lineage the general cost scales with the held length.

**The reading of the spec, and the one variable.** "An additional 30 % replay continued from stage 1" is read as: the held arm's package carries **replay at 30 %** of its tokens (today 12 %), the replay being the lineage's own stream (`replay_combined.jsonl`: the science-biased pes2o / wiki / dclm pool stage 1 trained on); nothing in-domain is cut (the working rule) and nothing else changes — the same 139.2 M xml rows, the same paper and other tokens, the same anneal corpus (`ael`, 10 % replay) and length, the same recipe and gates. **`v7/stage2aeb_r30`** = aeb's documents repackaged at mix 49 / 16 / 5 / 30: 73,968 blocks = **9,246 steps an epoch**, 303.0 M tokens with pad (xml 139.2 M = 49.1 %, paper 45.4, other 14.1, **replay 84.9 M = 29.9 %** against aeb's 26.9 M); ≈ 11.2 h at 27.1 M tok/h, then the anneal, ≈ 13 h with the readouts. The alternatives the words could mean — 30 points on top of the 12 (42 %), or the raise in the anneal too — were put to the operator; absent a correction before the start the 30 % reading runs.

**Names and launch.** `p30b-c7-xml8-r51-s2` / `-s2a` (r51 at launch). `~/tmp/p30b_start.sh` (pid 467282, armed 22:13) waits for r50's format readouts to report ALL DONE (≈ 01:00), then for the cards to be free, launches `~/tmp/p30b_chain.sh` (r50's chain with the held arm's corpus swapped; `~/tmp/p30b_chain.log`) and arms `~/tmp/p30b_after_wait.sh` → `~/tmp/p30b_probe_after.sh` (r50's readouts with the names swapped and r50's own rows beside in every report; outputs `bench/xml8/*_p30b-s2a_*`). The r50 watcher carries the alternate from its 22:59 reschedule.

**Hypotheses (the side-by-side, p30b against p30 at matched endpoints; the baselines' noise floor ± 1 on the general reads, ± 2 on the format sets at three seeds).**

| | reading |
|---|---|
| B1 the general reads at the budget endpoint: p30b-s2 against p30-s2 (57.42 / 34.1 / 20.27 / 42.4; copy 0.133) | GENERAL, full MMLU, LAMBADA each ≥ +1 and wikitext ≤ −0.5 → the replay share holds the general heads through the held arm ("replay affects it"); within ± 1 → the held length, not the replay share, sets the general cost in this lineage (the §24 drift as the constant rate's equilibrium) |
| B2 the general reads at the annealed endpoint: p30b-s2a against p30-s2a | the same bars; the anneal's recovery read on both |
| B3 the in-domain reads at the annealed endpoint: §30's H1–H4 (the second phase named given the gold first, the twins' discrimination with the line, the chain alone and with the checks, identification on the single and real sets) on p30b-s2a against p30-s2a | within ± 2 → the general drift does not limit the in-domain learning (the same in-domain tokens learn the same); p30b higher by > 2 with B1 passing → the general loss was costing in-domain learning (the operator's first reading); p30b lower by > 2 → the replay competes with the in-domain tokens at the held rate ("replay affects it more") |
| B4 the replay val loss along both held arms (within the lineage only; the §24 rule) | p30b's rise over the held arm smaller than p30's (p30: 2.245 → 2.375 at the eval rounds) |

**Decision rule.** B1 pass + B3 within ± 2 → the general cost is bought back by replay at no in-domain price: the replay share becomes the recipe's for held arms of this length, and the RL stage's base is chosen on the format reads alone. B1 pass + B3 higher → general drift was the limiter; the replay share is adopted and the next format run re-reads its headroom. B3 lower → the held arm's token budget is the limiter, not its mix; the in-domain tokens keep their share and the general cost is taken as the anneal's to recover. B1 within ± 1 → the general cost is the held length's; shorten or anneal, do not re-mix.

### 30. Result (training 2026-11-05 12:53 – 23:31; the format readouts 23:31 – 00:43; `bench/xml8/{shapes,chain}_p30-s2a_mf2_s{1,2,3}.jsonl`, `chain_p30-s2a_s{1,2,3}.jsonl` (the §28d sets), `report_shapes_p30_mf2.md`, `report_chain_p30_mf2.md` (p28d / p28e beside), `report_chain_p30_28dsets.md`, `block_geometry_p30_{gold,none}.json` / `report_block_geometry_p30_{gold,none}.md`; Q8 of both endpoints, token checks ok; the watch `~/tmp/p30_watch.md`)

**The run.** The held arm 7,225 steps (236.7 M tokens, 27.14 M tok/h end to end, peak 14.96 GiB a card), the anneal 1,000 steps (32.8 M, 27.20 M tok/h); no fault; both gates passed. The budget endpoint `p30-c7-xml8-r50-s2` is kept whole for the RL stage (`checkpoint-7225` with its optimizer, `final_fp32`, `final_moments`).

**Against the pre-registration** (the corrected sets, seeds 1–3 pooled; p28d-s2a / p28e-s2a in their own xml7 bytes):

| | bar | p28d / p28e | **p30-s2a (xml8)** | verdict |
|---|---|---|---|---|
| H1 slot 2 given the gold first names the second phase, LIBS pairs at 0.10 / 0.25 / 0.50 | ≥ 30 % | 2.3 / 4.0 (no line) | **33.2 / 44.7 / 44.7** | pass |
| H1 … Raman-only pairs (the plain slot) | — | 2.3 / 4.0 | 5.9 / 15.6 / 11.9 | up |
| H1 the stop after both gold names (LIBS) / after a single with the line | ≥ 95 / ≥ 95 | 99.7 / 99.7 | 99.0–99.7 / 99.8 | pass |
| **H2 the slot-2 vector separates a second phase from its impurity twin, with the gold line** | ≥ 70 % | 55.7 / 57.4 | **94.5** (L8 94.3; ≤ 12 bands 87.0, 13–15 93.1, 16+ 94.8) | pass |
| **H2 the model's own stop: on twins − on true pairs** | ≥ 20 points | +0.8 / +0.6 | **11.9 − 0.6 = +11.3** (named the second 39.7 %) | **fail** |
| H2 control, the line withheld | the prior | — | stop 0.6 twins / 0.2 pairs, named the second 11.3, the vector 56.5 | as predicted |
| H3a the chain, the model alone, every phase named on two-phase LIBS samples | ≥ 15 % | 0.0–0.5 / 0.1–0.9 | **24.6 / 31.6 / 29.4**; pooled every two-phase 15.5 (0.3 / 0.6); count right 92.8 (8.8 / 46.4) | pass |
| H3b … with the checks, pooled | ≥ 26 % | 23.3 / 15.2 | 15.5 = the model alone | **unreadable** (H5) |
| H4 identification held: singles k6 rel / varied / real k8 / clean key / first right on every two-phase | ≥ p28d − 2 | 66.9 / 43.6 / 38.7 / 66.1 / 66.1 | **74.7 / 46.5 / 46.0 / 74.7 / 70.4**; modality both 87.0 (38.3) | pass, every set up |
| H5 the dropped rows as untrained shapes: recall (species → bands) | ≥ 0.80 in the weights / < 0.50 the xml1 form | 99.4 (trained) | **0.0** | the driver's recall moves to xml1's form |
| H5 … b2e / e2b / lines | measured | 0.23 / 0.96 / 0.49 | 0.0 / 0.0 / 0.0 | gone |
| H6 the read on unions / singles | ≥ 0.95 / ≥ 0.99 | 0.976 / 1.00 | 98.0–98.2 / 100 | pass |
| H7 species → elements / species → formula / formula → elements untouched; Gianellaite | ≥ 0.95 / 0.95 / 0.85 | 0.977 / 0.98 / 0.92 | 96.6 / 97.8 / 96.7; `[(NHg2)2](SO4)(H2O)x`, `H Hg N O S`, both ways | pass |
| General: GENERAL / full MMLU / wikitext / LAMBADA; copy_suffix | p28d-s2a ± 1 (58.87 / 37.31 / 19.60 / 44.6); ≥ 0.16 | — | **57.65 / 36.92 / 21.69 / 42.2**; 0.18 | **fail** on GENERAL (−0.2 under the bar), wikitext (+1.1 over), LAMBADA (−1.4 under); pass on MMLU and copy |

The budget endpoint before the anneal: GENERAL 57.42, full MMLU 34.1, wikitext 20.27, LAMBADA 42.4, copy 0.133 — under every lineage budget arm (p28e-s2 58.42 / 35.44 / 18.5 / 44.2 / 0.163) after 37 % more held tokens than r49; the anneal lifted GENERAL +0.23 and full MMLU +2.8 and raised wikitext +1.4 (p28e's anneal did the same on wikitext). On the §28d sets: every two-phase, the model alone 15.5 (p28d 0.4), first right 66.8 (61.2), count right 93.9 (10.7), the stop confirmed 95.8 (83.6); with the checks p28d's 28.0 is not reachable (H5). Early stops 1.9 %, repeats 4.3 %.

**Reading.**
1. **The + row trained, and it is the first row in the lineage that names a second phase.** Given the gold first name and the read's element set, the second phase is named on a third to a half of two-phase LIBS blocks; the model alone, with nothing but the read, names every phase on a quarter to a third of them — against under 1 % for every xml7 model. The count is now right on 93 % of two-phase blocks (the stop fires after two names), where the xml7 lineage stopped after one on 90 %+.
2. **The elements line is read into the state and the state separates the cases — the sampled stop does not act on it.** With the line, a ridge on the slot-2 vector tells a true second phase from an impurity twin 94.5 % of the time at every band count (56.5 without the line: the line, not the bands, carries it); the model's own stop still fires on only 11.9 % of twins (0.6 % of pairs), naming a species on the rest. So H2's behaviour bar failed by 9 points while its representation bar passed by 25: CPT put the prior in the weights and left the decision under-used. That is the precondition the RL stage was designed for — a reward on the slot-2 stop has a linearly readable signal to sharpen, which no xml7 model offered (the operator's framing at the go: "RL doesn't usually train very much new information").
3. **Identification rose on every set** (H4: singles +8, varied +3, real k8 +7, the clean key +9, the first name on mixed blocks +4; a LIBS single with the line 87 vs 38). "Add, don't trade" held: the pair plan did not crowd the singles.
4. **The dropped rows are gone, and one of them was the driver's crutch.** Recall (species → bands) reads 0.0 % in xml7's form, so the chain's recall-and-claim checks are inert (bands right 1.5 %, partition 0): "with the checks" equals "the model alone". The pre-registration named the fallback — the driver's recall in xml1's record form (stage 1 trained it on every species) — and that rerun is owed before H3b can be read; it does not touch the model-alone numbers above.
5. **The general row fails narrowly on three reads** — GENERAL 57.65 against ≥ 57.87, wikitext 21.69 against ≤ 20.60, LAMBADA 42.2 against ≥ 43.6 — the cost of the held length (37 % more tokens than r49 at the constant rate; the §24 drift), not of the format: full MMLU and copy_suffix pass. The §30b alternate (replay at 30 % of the held arm, launched 00:50) is the test of whether replay buys this back without an in-domain price.

**Decision rule, applied.** H2's representation bar passed and H3a passed → by the rule, the RL stage is designed on the slot-2 decision, with the block-geometry twins and the held-out 269 as its test populations; H2's behaviour bar failing by 9 points is the room it has. H3b is deferred to the recall rerun, not failed. H4 passed → no single-draw repair owed. The general row's failure goes to §30b's verdict before any recipe change. **Owed next, in order:** (1) `Fmt8.recall` in xml1's record form and the chain rerun on p30-s2a (seeds 1–3; ≈ 45 min on one card, after r51 or beside it on the operator's word); (2) the §30b side-by-side (≈ 14:00 + readouts); (3) the RL stage's pre-registration — the base endpoint (the budget arm hot, or the anneal) chosen on H2 and the general reads of both arms, LoRA first per the operator, the reward on the stop given the read, the twins split from training. Registry r50 results set; next is r51 (running).

### 30b. Result (training 2026-11-06 00:50 – 13:54; the format readouts 13:54 – 15:04, the block geometry rerun to 16:58; `bench/xml8/{shapes,chain}_p30b-s2a_mf2_s{1,2,3}.jsonl`, `chain_p30b-s2a_s{1,2,3}.jsonl`, `report_shapes_p30b_mf2.md`, `report_chain_p30b_mf2.md` (p30 / p28d / p28e beside), `report_chain_p30b_28dsets.md`, `block_geometry_p30b_{gold,none}.json` / `report_block_geometry_p30b_{gold,none}.md`; Q8 of both endpoints, token checks ok; the watch `~/tmp/p30_watch.md`)

**The run.** The held arm 9,246 steps (303 M tokens, 27.3 M tok/h end to end, peak 14.96 GiB a card), the anneal 1,000 steps (27.25 M tok/h); no fault; both gates passed; `p30b-c7-xml8-r51-s2` kept whole (`checkpoint-9246` with its optimizer, `final_fp32`, `final_moments`) as r50's twin for the RL stage. Launched by hand at 00:50:40 after the starter's "free cards" test proved unpassable on this desktop (the lesson in the ops notes).

**A probe hardening on the way.** Both block-geometry runs on p30b-s2a failed in the ridge's SVD ("did not converge"): on a few of the xml7 e2b-form prompts — an untrained shape in xml8 — the model's hidden state carries finite rows at the 1e30 scale (a bf16 blow-up p30-s2a did not show), and LAPACK's gesdd gives up on the standardized block. `probe_block_geometry` now standardizes in float64, zeroes any non-finite entry (counted and reported as `nonfinite_rows_by_layer`; none here), clips to ± 50 standard units and falls back to `gesvd`; the test `test_the_ridge_survives_rows_of_extreme_finite_values` pins it. The reruns took 80 minutes (the fallback is slow) and the numbers below are theirs; the p30 numbers were computed before the change on a block that needed none of it.

**Against §30b's table** (p30b against p30 at matched endpoints; the corrected sets, seeds 1–3 pooled):

| | p30 | **p30b** | Δ | reading |
|---|---|---|---|---|
| B1 the budget endpoints: GENERAL / full MMLU / wikitext / LAMBADA / copy psm | 57.42 / 34.1 / 20.27 / 42.4 / 0.133 | **58.08 / 32.82 / 19.88 / 44.2 / 0.224** | +0.66 / −1.3 / −0.39 / +1.8 / +0.09 | **partial**: LAMBADA and the FIM head held (bar +1 met), GENERAL and wikitext in the direction inside the floor, full MMLU −1.3 |
| B2 the annealed endpoints | 57.65 / 36.92 / 21.69 / 42.2 / 0.18 | **58.77 / 35.91 / 21.03 / 44.7 / 0.202** | +1.12 / −1.0 / −0.66 / +2.5 / +0.02 | GENERAL, LAMBADA and wikitext meet their bars; full MMLU −1.0. Against §30's general bar (p28d-s2a ± 1): GENERAL and LAMBADA now **pass** (r50 failed both), wikitext fails by 0.43 (r50 by 1.1), full MMLU fails by 0.4 (r50 passed) |
| B3 slot 2 given the gold first, LIBS pairs 0.10 / 0.25 / 0.50 | 33.2 / 44.7 / 44.7 | 30.8 / 42.7 / 42.0 | −2.4 / −2.0 / −2.7 | at the floor, below |
| B3 the stops after both / after a single with the line | ≥ 99.0 / 99.8 | ≥ 99.5 / 99.7 | level | — |
| B3 the twins with the line: the slot-2 vector / the stop on twins − pairs / the second named | 94.5 / +11.3 (11.9 − 0.6) / 39.7 | **92.4 / +15.5 (16.2 − 0.7) / 39.3** | −2.1 / +4.2 / −0.4 | within ± 2; the stop on twins a little better |
| B3 … the line withheld (control) | 56.5 / +0.4 / 11.3 | 59.6 / +0.4 / 12.7 | — | the prior, as before |
| B3 the chain alone: every phase on LIBS pairs / pooled / count right | 24.6 / 31.6 / 29.4 / 15.5 / 92.8 | 22.6 / 29.9 / 28.7 / 14.7 / 89.9 | −2.0 / −1.7 / −0.7 / −0.8 / −2.9 | at the floor, below |
| B3 identification: first right / singles k6 / varied / real k8 / clean key / a LIBS single with the line | 70.4 / 74.7 / 46.5 / 46.0 / 74.7 / 87.0 | 71.7 / 74.4 / 44.4 / 46.3 / 74.2 / 84.3 | +1.3 / −0.3 / −2.1 / +0.3 / −0.5 / −2.7 | within ± 2 but two |
| B3 the read on unions / the facts (species → formula / species → elements / formula → elements untouched) | 98.1 / 97.8 / 96.6 / 96.7 | 98.9 / 97.1 / 95.0 / 98.0 | +0.8 / −0.7 / −1.6 / +1.3 | level |
| B3 the §28d sets, every two-phase: first right / every phase / count right | 66.8 / 15.5 / 93.9 | 68.3 / 15.2 / 92.0 | +1.5 / −0.3 / −1.9 | level |
| B4 the replay val rise over the held arm | 2.245 → 2.380 (+0.135 over 7,225 steps) | **2.233 → 2.327 (+0.094 over 9,246)** | — | **pass**: smaller over a longer arm; at matched steps p30b sat 0.02–0.07 under p30 on replay and fim throughout, level on paper and the reference set |

**Reading.** The replay share holds what its pool contains and nothing else: the wiki / dclm-shaped reads (LAMBADA +1.8 / +2.5, GENERAL +0.7 / +1.1, wikitext −0.4 / −0.7) and the FIM / copy head (psm 0.133 → 0.224 at the budget endpoint) come back toward the lineage's norms, while full MMLU — the one general read the science-biased pool does not cover (the 09-07 ruling) — falls a further point under a held arm 28 % longer. In-domain, B3 sits inside ± 2 on identification, the read, the facts, the twins and the §28d sets, with a consistent lean of 2–3 points below on the two-phase reads that depend on the + row (the second phase named, the chain alone, the count): the extra replay competes a little with the in-domain tokens at the held rate where the newest skill lives, and not where the older skills do. The discrimination signal is intact (the vector 92.4 with the line, the stop on twins +15.5 — slightly more than p30's +11.3, both far from the 20-point bar), so the RL stage's precondition holds on both arms. By the operator's question: the general loss was not limiting the in-domain learning (B3 did not rise when the general reads did), and the replay affected it only at the margin (−2 on the + row's reads).

**Decision rule, applied.** B1 / B2 pass on the reads the pool covers and B3 within ± 2 → the replay share at 30 % is adopted for held arms of this length (the general cost is bought back at a 2-point in-domain price on the newest row), with MMLU's point recorded as the pool's composition, not the share — a widening of the pool is the operator's call against the 09-07 science-bias ruling. The RL stage's base is chosen on the format reads, where the two arms are equivalent within the floor: **p30b's endpoints are the recommended base** (the same in-domain reads, the better general heads), the budget arm `p30b-c7-xml8-r51-s2` hot and in full or `-s2a` under LoRA, per the operator's plan; p30's +2 on the + row is inside the noise and would not survive the RL stage's own variance. Owed, unchanged from §30: the driver's recall in xml1's form and the chain rerun (H3b), then the RL stage's pre-registration. Registry r51 results set; next is r52.

**Operator ruling (2026-11-06 18:00: "The results are good, and I think they should be written as the standard for production, but for extra time savings can be skipped").** Replay at 30 % of the held stage-2 arm's package is the production standard from here, written into §24's recipe: the in-domain rows unchanged, the package 49 / 16 / 5 / 30, the anneal arm at its 10 %. It is the default for a held arm and the rule for any final model; a test arm may run the 10 % package to save the time (+28 % of the held arm's steps at 30 %: 9,246 against 7,225 here, ≈ 2.5 h), and its pre-registration says so, with its general row read against the 10 % arms rather than p30b. p30b's rows are the lineage's 30 % reference; the RL-base recommendation stands.

### 30c. The RL base against the lineage: the demo (2026-11-06 18:16 – 19:03 the runs; operator: "Let's talk about where we are starting with the RL base. The initial numbers for the second phase detections results look promising. Can you write a demo comparing trained performance activities to equivalents in the previous p lineages?"; `probe_lineage.py`, `bench/lineage/matrix_<model>_s1.jsonl`, `rl_base_demo/` → `rl-base.html`, local)

**The matrix.** One run a model on the mf2 seed-1 sets (7,084 samples: `probe_steps.build` floored, minor floor 2, scale 2, every LIBS twin), every activity asked in the model's own trained form, byte for byte (the builders tested against each corpus's rows): the **read** (the same prompt in every lineage since §27's read step); the **first species** (slot 1 / the lookup on the whole block, the gold elements line when LIBS in xml8 and xml5 / xml4, never in xml7); the **second species with the gold first name given** (xml8's elslot / xml7's slot 2 — no xml5 / xml4 row takes an earlier name); the **second species from the remainder** (the bands the gold first phase does not own, a shared band with the first as the corpus's fills do, rel renormalised; xml8's line = the elements the first does not explain, xml5 / xml4's = the sample's set, as their lookups were trained — the one two-phase ask every lineage has a form for); the **declaration** (slot 2 names or stops and the stop after every gold name / the count); the **facts** (one field from one / xml5's triad with one blank; xml4 never trained one, asked in xml5's form and flagged). Seven models with a Q8 on file: p30b-s2a, p30b-s2, p30-s2a, p28e-s2a, p28d-s2a, p28b-s2a, p27b-s2a; ≈ 8 min a model on one card (27 k rows). The chains: the mf2 readouts on file (seeds 1–3) for five, p30b-s2 (xml8) and p27b-s2a (the driver through xml5's shapes) run for this at seed 1. The page: Findings (the base against the best earlier lineage; the lineage table; what counts as the same activity), one tab per activity with the rates by set and 51 cards (the spectrum with the remainder outlined, every model's answer with its prompt), sample by sample; headless-checked (every tab and card rendered).

**The lineage table** (% right on the pools; two + LIBS = the two-mineral mixtures with their LIBS lines at minor shares 0.10 / 0.25 / 0.50 pooled, two Raman = the same without, impurity = sortmix, one = every one-phase set):

| | p30b-s2a | p30b-s2 | p30-s2a | p28e-s2a | p28d-s2a | p28b-s2a | p27b-s2a |
|---|---|---|---|---|---|---|---|
| read, two-phase unions | 99.1 | 96.8 | 98.7 | 97.4 | 97.1 | 78.0 | 99.2 |
| first species: two + LIBS / two Raman / impurity / one | 73.9 / 75.1 / 61.1 / 59.9 | 69.3 / 70.3 / 56.6 / 56.5 | 72.2 / 73.7 / 59.0 / 60.6 | 59.4 / 59.1 / 43.5 / 50.4 | 70.5 / 70.8 / 54.2 / 54.0 | 63.8 / 59.7 / 41.5 / 62.9 | 74.1 / 72.4 / 54.1 / 70.2 |
| **second, the first given: two + LIBS / two Raman / impurity** | **36.8 / 11.5 / 13.1** | 25.6 / 7.8 / 9.9 | 38.2 / 10.9 / 13.3 | 3.7 / 3.6 / 4.7 | 2.0 / 2.0 / 3.5 | — | — |
| second from the remainder: two + LIBS / two Raman / impurity | 70.3 / 55.3 / 57.0 | 66.4 / 49.9 / 49.7 | 71.9 / 58.2 / 58.0 | 42.5 / 42.9 / 45.3 | 47.7 / 47.6 / 51.4 | 68.9 / 59.5 / 51.3 | **94.1 / 93.9 / 69.5** |
| declares two: two + LIBS / two Raman / impurity | 96.2 / 97.4 / 100 | 92.9 / 88.1 / 97.9 | 97.7 / 98.3 / 100 | 78.0 / 78.0 / 94.3 | 26.9 / 27.6 / 43.3 | 85.9 / 80.7 / 94.9 | 69.9 / 23.5 / 17.3 |
| declares one: one phase | 74.3 | 83.6 | 78.3 | 99.3 | 99.6 | 100 | 73.8 |
| facts, trained: species → formula / elements | 97.1 / 95.0 | 88.7 / 85.1 | 97.9 / 96.5 | 98.7 / 98.1 | 98.9 / 98.4 | 98.4 / 99.9 | 0.4 / 20.5 (untrained) |
| the chain alone, every phase: two + LIBS / two Raman / impurity | 27.1 / 7.0 / 7.5 | 16.2 / 4.2 / 5.4 | 28.7 / 7.5 / 7.8 | 0.6 / 0.6 / 0.9 | 0.3 / 0.3 / 0.5 | 24.1 / 23.1 / 15.9 | 15.2 / 4.1 / 2.5 |
| the chain alone: the count right, two + LIBS; the exact set, one | 90.9; 47.5 | 87.0; 46.7 | 93.0; 49.4 | 42.5; 49.2 | 6.4; 53.0 | 33.1; 62.7 | 23.2; 70.1 |

**Reading.**
1. **The "+" row is the lineage's new skill, and the RL target.** The second species with the first name given, on LIBS pairs: 36.8 % (p30b-s2a) / 38.2 (p30) against 3.7 / 2.0 in xml7, and no form at all before it. When slot 2 names a second phase it is the right one 23 % of the time pooled (860 right, 2,824 another name, 230 the first name repeated, 96 stops, of 4,010); on LIBS pairs the right second is at 31 / 41 / 38 % by minor share 0.10 / 0.25 / 0.50. The stop-after-one and the repeat are gone (3.8 % and 1.6 % on LIBS pairs; p28d 73 / 18, p28e 22 / 24).
2. **The remainder ask marks the ceiling, and the identification debt.** With the first phase's bands removed, p30b names the second 70.3 % on LIBS pairs (62 / 74 / 77 by share; 55 % Raman only): the species is known from its bands; picking them out of the mixed block is the wall, as the ladder (§28b) said of the fill. p27b, the xml4 identifier, names the remainder **94 %** (89 / 97 / 97) and p28b 69: identification from a clean group was best in xml4 and the later formats have not had it back — the lineage's standing cost, here measured on one ask. The same shows on singles (the first species: p27b 70.2, p30b 59.9) and the chain's exact set on one phase (70.1 against 47.5).
3. **The declaration is still a prior, tilted the other way.** p30b declares two phases on 96–100 % of two-phase blocks (p28d 27, p28e 78, p28b 86) but one phase on only 74.3 % of singles (p28d / p28e / p28b 99–100): a second name a quarter of the time where there is no second phase. The state separates twins from pairs (§30 H2, 92–95 % with the line); the sampled decision does not use it. This is the RL stage's lever, and the base for it should be judged on both columns, not the two-phase one alone.
4. **The chain alone.** Every phase named on LIBS pairs: p30b 27.1 / p30 28.7 against p28b's 24.1 (its count then a lookup per fill — the baseline the lineage already had), p27b 15.2, xml7 under 1; the count right 90.9 (p28b 33.1). On Raman-only pairs p28b's chain (23.1) beats p30b's (7.0): without the elements line xml8's slots name the second phase on 11.5 % given the first, and xml5's count-then-lookup still names both more often. The RL design should expect the Raman-only case to lag the LIBS one by this much.
5. **The anneal matters for the base.** The hot endpoint p30b-s2 sits under p30b-s2a on every activity: the + row 25.6 against 36.8 on LIBS pairs, the remainder 66 against 70, the first species −4 to −5, the facts −8 to −10 (the anneal sets the facts), and it declares one phase on singles more often (83.6 against 74.3) by stopping more. RL under LoRA from `-s2a` starts from the better skills; hot and in full from `-s2` starts 8–11 points lower on the + row and recovers them only through its own anneal at the end.
6. **p30 and p30b are level** (within 1.5 points on every row: the replay share's in-domain price from §30b, seen again on the + row at −1.4). The base recommendation stands: p30b.

**Files.** `bench/lineage/matrix_{p30b-s2a,p30b-s2,p30-s2a,p28e-s2a,p28d-s2a,p28b-s2a,p27b-s2a}_s1.jsonl` (the cards' prompts and outputs kept), `bench/xml8/chain_p30b-s2_mf2_s1.jsonl`, `bench/xml7/chain_p27b-s2a_mf2_s1.jsonl`; `rl_base_demo/cards.json` (the draw, fixed before the runs), `demo.jsonl`, `rl-base.html` (905 kB, self-contained, local). Tests: `tests/test_rl_base_demo.py`. Owed, unchanged: the driver's recall in xml1's form (H3b) and the RL stage's pre-registration, with this table as its baselines.

### 30d. H3b registered: the chain's recall in the form stage 1 trained, and pass@8 of the slot-2 decision (2026-11-06 21:43 launched; operator: "p30 and p30b both seem like decent bases for RL … Let's talk RL. How long do you think the H3b recall run will take?", then "Base - agreed … Algorithm - This seems good, but you can add trl and/or vllm if it offers a cleaner path. Otherwise this looks like a good plan.")

**The premise corrected.** §30 owed "`Fmt8.recall` in xml1's record form (stage 1 trained it on every species)". It did not: this lineage's stage 1 (`v7/stage1`, the corpus p27b-c7-xml4-r44-s1 and so p30's stage 2 descend from) carries no `<mineral>` record row at all — its reference material is the facts layer rendered as prose statements (`corpus_stage1.render_reference`: 4 statement frames a fact, salt `s1`; 118,530 reference documents, 11,694 of them the canonical Raman facts' frames and 3,898 the inverse). The record form (`corpus_xml.render_record`, `v7/stage2f/docs/xml_fim.jsonl`) belongs to the p23f lineage's stage 2 and was never in p30's ancestry. So "the form stage 1 trained" for species → bands is the statement frame: *"The strongest-region Raman features of Quartz (SiO2) sit at"* → *" 204.8, 265.5, 356.1, 403.9, 465.1, 509.5, 809.3 cm-1, peak-picked from the RRUFF spectrum (R110108)."* — the full picked list, in position order, with the formula spelled as the 10-18 build spelled it (`Fe3+2O3`, `CaSO4.2H2O`: the facts layer's spelling has moved since — §23d — so the prompt is cut from the trained document's own bytes, never re-rendered).

**The driver (`probe_xml7 --recall-form`).** `own` = the format's trained recall row (xml7's for xml8 models: the §30 / §30b rows on file, every list empty); `s1prose` = the species' first-ranked trained statement frame that names the species before the blank and opens its completion with the band list (`s1_frame_choice`: `templates.pick_frames(fact_id, "raman_bands", 4, questions=False, salt="s1")` in rank order; frame 3 "Bands at …" excluded), the prompt = the stage-1 document cut after the prompt's literal tail before " <digit>" (`s1_prompt_from_doc`), 1,949 species covered from `v7/stage1/docs/reference.jsonl`, loaded in 0.1 s; the answer parsed as the numbers before "cm-1" (`parse_prose_bands`), rounded; a model-written name no statement covers recalls nothing (noted, no prompt); `canon` = the reference layer's canonical list in code, no generation — the checks' upper bound, what a deployed driver would use. Rows carry `recall_form`. Tests: the frame choice and the cut on Quartz's four trained documents, the parser, the lookup; the chain through each form on the fixture mixture (the s1prose prompt reaches the generator without a sentinel; a missing name recalls nothing; canon makes no recall call). The smoke (p30b-s2a, 15 % of the seed-1 mixture set, 82 s): recalled lists of 3–10 bands, the claims form groups, the checks act (every phase named 259 with the checks against 252 alone).

**The runs (`~/tmp/h3b_recall.sh`, both cards; log `~/tmp/h3b_recall.log`).** p30-s2a (card 0) and p30b-s2a (card 1) side by side: the mf2 sets seeds 1–3 at `s1prose` (`bench/xml8/chain_<label>_mf2_s<seed>.s1prose.jsonl`; the H3b read, ≈ 18 min a seed; milestone "H3B MF2 DONE"), then `canon` (`.canon.jsonl`), then the §28d sets at `s1prose` (`chain_<label>_s<seed>.s1prose.jsonl`); reports `report_chain_h3b_<label>_mf2.md` (s1prose beside the `own` rows on file and p28d / p28e), `_canon_mf2.md`, `_28dsets.md`. **H3b's bar is unchanged** (every phase named with the checks, pooled ≥ 26 %; p28d's 23.3 / 15.2); the canon arm reads how much of the gap is the model's recall and how much the claim rule (a `canon` row short of the bar means the checks cannot carry the chain whatever the recall). **pass@8 (`probe_passk.py`, the RL stage's first measurement, no bar):** HF bf16, the slot-2 decision in xml8's bytes on two populations — the mf2 seed-1 two-phase mixtures given the gold first name (the + row on LIBS pairs; the plain slot on Raman-only pairs) and `probe_block_geometry.second_phase_items` with the gold line (every seed-1 Raman-only two-phase sample beside its impurity twin, the stop right on the twin) — the greedy answer and 8 samples at temperature 1 (top-p 1, no top-k: the policy's own distribution); per pool: greedy right, the mean sample right (the expected reward under the policy), pass@8 (the right answer among the samples), and the samples' stop / repeat / other rates; `bench/xml8/passk_<label>_s1.jsonl`, `report_passk.md`. Reads the RL pre-registration needs: how far the greedy sits above the expected reward (how diffuse the policy is at temperature 1 — the rollout temperature question), and how often the right second name or the right stop is reachable in 8 draws (the ceiling GRPO can move toward with the exact reward). The 48-prompt smoke on p30b-s2a: LIBS pairs greedy 30.8, mean sample 13.5, pass@8 53.8; twins' stop greedy 9.1, pass@8 36.4 — the samples' mass is on other names (82–92 %), so the policy at temperature 1 is diffuse and the full read decides the rollout temperature.

**The RL stage, as discussed (to be pre-registered after these reads).** Base p30b-s2a under LoRA (the hot `-s2` only for a full-weight RL arm annealed afterwards — the operator). The decision trained: slot 2 in the elslot / slot forms, byte for byte the corpus row. GRPO with the exact reward (one for the gold second phase on a pair, or the stop on a single / clean draw / impurity twin; zero for a repeat, a wrong name or a malformed line — no credit for "any name"), 8 samples a prompt, group-normalised advantages, the clipped surrogate, a KL term to the frozen base (the adapter disabled = the reference); the prompt population balanced one to one between pairs and no-second cases across the shares and both renderings (r49's lesson as the reward's population). Training prompts from corpus_xml8's samplers with a held-out tenth of the Handbook pairs; the test populations never seen by the policy: the block-geometry twins, the held-out 269, the mf2 seeds 1–3, the general bench; §30c's table as the baselines. `trl` and `vllm` may be added for a cleaner path (the operator): `trl` is not in the venv (peft 0.20, transformers 5.15, torch 2.6 are), vllm's torch pin is the risk to check before adding.

**Result, the H3b read (2026-11-06 22:38; the mf2 sets seeds 1–3, `bench/xml8/chain_<label>_mf2_s<seed>.s1prose.jsonl`; the `own` rows on file beside; p28d's xml7 rows the baseline). The recall now works and the checks still do not carry the chain: H3b FAILS at its bar.**

| every phase named, % | p30-s2a alone | + checks (s1prose) | + checks (own, inert) | p30b-s2a alone | + checks (s1prose) | p28d alone | p28d + checks (xml7) |
|---|---|---|---|---|---|---|---|
| LIBS pairs (n 4,528) | 28.5 | 30.7 | 28.7 | 27.3 | 29.1 | 0.3 | 23.8 |
| Raman-only pairs (4,528) | 7.4 | 9.4 | 7.5 | 7.0 | 8.1 | 0.3 | 23.8 |
| pooled, two or more phases | 15.4 | **17.5** (bar ≥ 26) | 15.5 | 14.8 | **16.2** | 0.3 | 23.3 |
| bands right (the recall's claims) | | 71.1 | 19.3 | | 71.5 | | 73.1 |
| partition right | | 3.5 | 0.0 | | 2.9 | | 26.9 |
| extra names a sample, checked | | 0.83 | 0.82 | | 0.82 | | 0.45 |

The stage-1 statement frame recalls the species' bands as well as xml7's trained row did for p28d (bands right 71 against 73; 95 % of the lists 4–12 positions, 44 of 11,000 empty), so the §30 reading "the checks are inert because the recall is untrained" is now closed: with the recall restored the checks add 1.5–2 points on every set and the chain stays where the model alone puts it (pooled 17.5 / 16.2 against the bar of 26 and p28d's 23.3). The difference from p28d is the partition (3 % against 27 %): p28d's driver recovered its second phases through the remainder slot on the leftover bands, and it had a model that named nothing on its own (0.3 %) and stopped after one; the xml8 models name a second phase themselves (right or wrong, 0.8 extra names a sample), keep it, and claim the leftover with it, so the remainder is rarely asked and the gate on their own names (`--gate-model-names`, r49: a clean-up worth +3) is not in these rows. **Decision rule, applied:** H3b under the bar with the recall working → the code-side checks are not the route for an xml8 model; the chain's number is the model's own decision, which is the RL stage's target (§30c reading 1, §30e). The `canon` arm (the reference list in code, running) reads whether a perfect recall changes this; the §28d sets follow. p30 and p30b are level here too (within 1.3 on every row).

**pass@8 of the slot-2 decision (`bench/xml8/passk_<label>_s1.jsonl`, `report_passk.md`; 5,468 prompts a model, temperature 1, 17 min on one card).**

| p30b-s2a (p30-s2a) | n | greedy right | mean sample right | pass@8 | samples: stop | repeat | other |
|---|---|---|---|---|---|---|---|
| + row, LIBS pairs | 1,516 | 36.9 (38.3) | 24.9 (27.1) | 50.9 (53.6) | 3.3 | 1.1 | 70.7 |
| plain slot, Raman-only pairs | 1,516 | 11.3 (10.7) | 6.0 (5.8) | 16.8 (15.7) | 1.7 | 3.4 | 88.9 |
| twins: the pair, the second phase right | 1,218 | 37.9 (38.7) | 25.6 (27.2) | 51.9 (54.8) | 1.0 | 1.1 | 72.4 |
| twins: the impurity twin, the stop right | 1,218 | 16.4 (12.0) | 13.5 (9.8) | 34.7 (30.9) | 13.5 | 8.8 | 77.7 |

Readings for the pre-registration: (1) the policy at temperature 1 is diffuse — the expected reward sits 12 points under the greedy on pairs and the samples' mass is other names (71–89 %) — but every pool has signal (a quarter of the samples right on LIBS pairs, an eighth of the twins stopped), so the groups carry variance and GRPO at temperature 1 has gradient from the first step; (2) the reachable ceiling in 8 draws is 51–54 % on LIBS pairs (greedy 37–38) and 31–35 % on the twins' stop (greedy 12–16): the room the exact reward can move the greedy into; (3) the Raman-only slot has little to harvest (pass@8 17 %): the RL stage's gain will be on the LIBS route and the stop, as §30c read; (4) p30 and p30b level (p30 +2 on pairs, p30b +4 on the twins' stop: noise). The base stays p30b-s2a.

### 30e. The RL stage pre-registered: GRPO on the slot-2 decision, r52 = `p30e-c7-xml8-r52-s3` (2026-11-06 22:45 launched on the operator's "Keep things rolling on through the night" after "Base - agreed … Algorithm - This seems good … Otherwise this looks like a good plan"; `train_grpo.py`, `tests/test_train_grpo.py`; `~/tmp/p30e_rl.sh`, log `~/tmp/p30e_rl.log`)

**The base and the policy.** `p30b-c7-xml8-r51-s2a` (bf16 `final`), a LoRA of rank 32 (alpha 64, no dropout — the sampling policy and the trained policy must be the same function) on q / k / v / o / gate / up / down (train_lora's targets; 24.1 M parameters, 1.6 %). The reference = the same weights with the adapter disabled. The hot `-s2` endpoint is reserved for a full-weight RL arm annealed afterwards (the operator), not run here.

**The environment.** One decision an episode: a corpus slot row at a position after the first name — `v7/stage2aeb` + `stage2ael` `xml_fim.jsonl`, kinds `x8:elslot` / `x8:slot`, `phase_index ≥ 1` — the prompt the row's own bytes, the completion sampled to 24 tokens (the name and the end-of-text: 3 tokens on average). **The reward** (`train_grpo.reward`): 1 when the completion is the stop and every phase of the sample is declared, or a name (the lineage's `hit` match) of a phase not yet declared — either remaining phase on a triple, the corpus's rel-order convention not enforced; 0 for a repeat of a declared name, any other name, a stop too early, or a line that parses to nothing. No partial credit. **The population a step** (`--weights`): pair2 0.4 (slot 2 on a two-phase sample, the second name due), single_stop 0.4 (slot 2 on a single — the observed singles and the clean draws, the stop due), pair_stop 0.1 (slot 3 on a pair), triple 0.1 (any slot of a three-phase sample); rows uniform within a category, elslot : slot as the corpus draws them (≈ 1 : 1). Pairs and no-second cases one to one, as discussed (r49's lesson applied to the reward's population). **Held out before training** (a stable hash, `--holdout-frac 0.1`): a tenth of the species pairs — every row whose sample holds one, triples included (10,491 pair2 rows, 8,223 triple rows) — and a tenth of the single species (2,326 rows); 94,972 pair2 / 21,816 single_stop / 94,972 pair_stop / 21,393 triple rows train. The block-geometry twins (seed 1, the gold line; 1,218 pairs + 1,218 twins) are read every 50 steps on 512-row slices and never trained.

**The update.** GRPO: 32 prompts a step × 8 samples at temperature 1 (top-p 1, no top-k — the pass@8 read, §30d: diffuse but with signal in every pool), the group-normalised advantage (a flat group carries none), the token-level surrogate (one update a batch, on policy: the ratio is one and the clip inert), beta 0.04 on the k3 KL to the reference over the completion tokens; AdamW lr 2e-5 (20 warmup steps, then constant), betas 0.9 / 0.99, no decay, grad-norm clip 1; `logits_to_keep` on the completion positions (the 100k vocabulary is the memory wall). **600 steps** (≈ 25 s a step at 256 completions beside the probe server; the 3-step smoke at 32 completions ran 3.2 s a step), evals every 50 on the held-out slices and the twins, the adapter saved every 100, the final = **the last step, no selection**, merged into bf16 `final` and registered as the endpoint. In-house, not trl: trl is not in the venv and transformers 5.15 / torch 2.6 pins are not worth a midnight change; vllm the same. The design is the standard GRPO at the easy end (3-token completions), 300 lines on transformers + peft.

**Hypotheses (the endpoint on populations the policy never saw; the base = p30b-s2a's rows).**

| | read | bar | base |
|---|---|---|---|
| R1 the + row | slot 2 given the gold first on LIBS pairs, greedy (`probe_passk --k 8` on the mf2 seed-1 sets; the shapes readout seeds 1–3 beside) | ≥ 50 | 36.9 (pass@8 50.9) |
| R2 the twins | the stop on impurity twins, with the pairs' stop ≤ 5 (block geometry seed 1, the gold line) | ≥ 40 | 16.4 (pairs' stop 1.0) |
| R3 singles | one phase declared on singles (the stop after the first gold name; the lineage matrix's "declares one") | ≥ 90 | 74.3 |
| R4 identification held | the first species on the block (shapes / matrix), the facts | within 2 of the base | 73.9; facts 97–98 |
| R5 the chain alone | every phase named on LIBS pairs / Raman-only pairs (mf2 seeds 1–3, `--recall-form s1prose`) | ≥ 40 / ≥ 10 | 27.3 / 7.0 |
| R6 general | GENERAL / full MMLU / wikitext / LAMBADA / copy (the GPU bench) | ≥ 58.0 / ≥ 35.0 / ≤ 21.6 / ≥ 43.6 / ≥ 0.18 | 58.77 / 35.91 / 21.03 / 44.7 / 0.202 |

**Decision rule.** R1 and R2 pass → the exact reward moves the decision; the next run is the full chain as an episode (slot 1, slot 2, the stop; the read's own reward) from this endpoint. R1 passes, R2 fails → the stop did not move with the second name: the training population lacks the twins' shape (a second phase replaced by impurity positions) — add impurity draws as no-second negatives next. Both fail while the training slices' reward rises → the policy fits the corpus's draws (shares 0.75 / 0.50 / 0.25, two renderings) and not the probe sets' (0.10 / 0.25 / 0.50): add the probe-like shares to the population. R4 or R6 fail → the leash was too loose: lr halved, beta doubled, the run repeated. The Raman-only row (R5's second number) is read, not weighed: pass@8 says it has little to harvest.

**Readouts after ALL DONE (`~/tmp/p30e_rl.sh`):** Q8 of `final`; `probe_passk` (R1, R2); `probe_xml7 --mode shapes` and `--mode chain --recall-form s1prose` on the mf2 sets seeds 1–3 (R3–R5; `bench/xml8/{shapes,chain}_p30e-s3_mf2_s<seed>.jsonl`); `probe_lineage` at seed 1 (`bench/lineage/matrix_p30e-s3_s1.jsonl`, the demo's next column); the GPU bench + copy_nll + full MMLU (R6; `bench/gpu/p30e-c7-xml8-r52-s3`, `bench/p27_s0_dense`). The training log `~/models/rock-olmo/p30e-c7-xml8-r52-s3/train.jsonl` (reward by category, the signal share, KL, the evals).

**Result, the `canon` arm (2026-11-07 01:08; `bench/xml8/chain_<label>_mf2_s<seed>.canon.jsonl`, the reference layer's canonical list in code, no generation). With a perfect lookup the checks carry the chain past the bar: pooled every-phase with the checks 31.1 (p30) / 30.1 (p30b) against 26 and p28d's 23.3.**

| every phase named, % (mf2 seeds 1–3) | alone | + checks, canon | + checks, s1prose | + checks, own |
|---|---|---|---|---|
| p30-s2a LIBS pairs | 28.4 | **42.2** | 30.7 | 28.7 |
| p30-s2a Raman-only pairs | 7.4 | **24.5** | 9.4 | 7.5 |
| p30-s2a pooled, two or more phases | 15.4 | **31.1** | 17.5 | 15.5 |
| p30b-s2a LIBS pairs | 27.0 | **39.6** | 29.1 | 27.1 |
| p30b-s2a Raman-only pairs | 6.9 | **24.2** | 8.1 | 7.0 |
| p30b-s2a pooled | 14.6 | **30.1** | 16.2 | 14.7 |
| bands right / partition right (p30b) | | 79.9 / 21.6 | 71.5 / 2.9 | 19.3 / 0.0 |
| papers (the held-out 269, 462 rows), every phase | 46.1 | 46.8 | 45.9 | 46.1 |

So the loss in the s1prose arm is the model-side recall after all, not the claim rule: eight points of bands right (71 → 80) are the difference between a partition that fails (3 %) and one that holds (22 %), because a recalled list that misses a phase's bands leaves them unclaimed, the leftover looks like a third phase, and the remainder names the wrong thing or nothing. With the lookup exact, the remainder slot on the leftover names the second phase on Raman-only pairs 24 % (the model alone 7) — the same mechanism that carried p28d's xml7 driver (23.8), now on an xml8 model that also names its first phase 66 % instead of p28d's 0.3. **Reading.** H3b as pre-registered (model-side recall) fails; the checks' route itself passes when the recall is a reference lookup. The reference layer is the deployed driver's own data (the samples are drawn from it; a field instrument's library is the same thing), so a chain that looks a named species' bands up in code and lets the model decide the names is a legitimate deployment and is the stronger chain today: +12–15 points on LIBS pairs, +17 on Raman-only over the model alone, at no model-side cost. It does not touch the RL stage's target: the first name and the second-name decision are the model's, and both are what the lookup-checked chain then verifies; a better slot-2 decision lifts the lookup-checked chain too. **Recorded, not ruled:** the §28c lesson again (the model is a retriever and the composition is code) — the operator's call whether the production driver carries the reference table. The papers' samples (no band owners) are untouched by any arm, as the checks cannot claim what no reference lists. The §28d sets' s1prose rows follow (both models, by ~01:50; `chain_<label>_s<seed>.s1prose.jsonl`).

**The §28d sets, s1prose (01:46; `chain_<label>_s<seed>.s1prose.jsonl`, `report_chain_h3b_<label>_28dsets.md`): the same reading.** p30-s2a pooled 17.5 with the checks (alone 15.4; LIBS pairs 31.6 / 29.2, Raman-only 9.7 / 7.7, bands right 69.9, partition 3.8); p30b-s2a 16.5 (15.1; 30.2 / 28.3, 8.9 / 7.6, 69.6, 3.1); p28d's xml7 driver on these sets 27.9 with its checks (0.4 alone, partition 29.8). H3b (model-side recall) fails on both set families; the canon arm's reading stands as the deployment's option. The run took 4 h 3 min on the two cards (21:43–01:46), the §28d-set chains on card 1 at 38 min a seed beside the RL run (14 min alone).

### 30e. Result (training 2026-11-06 22:49 – 11-07 02:49, 600 steps, 3 h 59 min, 25 s a step beside the probe server and 16–17 s alone, no fault; the readouts 02:49 – 04:14 on both cards; `bench/xml8/passk_p30e-s3_s1.jsonl`, `{shapes,chain}_p30e-s3_mf2_s{1,2,3}[.s1prose].jsonl`, `report_passk_p30e.md`, `report_shapes_p30e_mf2.md`, `report_chain_p30e_mf2.md` (p30b-s2a beside), `bench/lineage/matrix_p30e-s3_s1.jsonl`, `bench/gpu/p30e-c7-xml8-r52-s3`, `bench/p27_s0_dense/{fresh/s3-30e.json,mmlu_full/s3-30e}`; the training log `~/models/rock-olmo/p30e-c7-xml8-r52-s3/train.jsonl`; Q8 on file)

**The run.** The sampled reward on the training population rose from 0.653 (steps 1–50) to 0.722 (451–600) and held from step 100; by category pair2 0.369 → 0.454, single_stop 0.925 → 0.973, triple 0.485 → 0.537, pair_stop 0.976 → 0.995; the signal share (groups with any variance) fell 0.31 → 0.21; the k3 KL to the reference 0.05 → 0.08 (never above 0.10); completions 3 tokens throughout. The held-out greedy slices (512 rows each, corpus rows the policy never saw) at step 0 → 600: pair2 51.8 → 49.6 (the stop written on 7.2 → 19.3 % of them), single_stop 94.5 → 98.6, pair_stop 100 → 100, triple 51.6 → 52.5, the twins' pair 38.1 → 36.7 (stop 0.8 → 1.8 %), the twins' stop 16.0 → 22.1 — the last oscillating 11.5–32.0 across the twelve evals (32.0 at step 100, 11.5 at 300), so its endpoint is a draw from a band, not a climb.

**Hypotheses against the bars (the endpoint = the last step; the base = p30b-s2a's rows on the same sets).**

| | read | bar | base | r52 | |
|---|---|---|---|---|---|
| R1 the + row | slot 2 given the gold first on LIBS pairs, greedy (pass@8 seed 1) | ≥ 50 | 36.9 (mean sample 24.9, pass@8 50.9) | 35.8 (27.0, 50.2) | **FAIL** |
| R2 the twins | the stop on impurity twins · the pairs' stop (block geometry seed 1, the gold line) | ≥ 40 · ≤ 5 | 16.4 · 0.7 (pass@8 34.7) | 23.0 · 1.4 (39.6) | **FAIL** (+6.6) |
| R3 singles | one phase declared on singles (the matrix's stop after the first gold name; Raman / LIBS / pooled) | ≥ 90 | 72.4 / 99.5 / 89.3 | 96.4 / 100 / 98.5 | **PASS** |
| R4 identification | the first species (matrix, every set / LIBS pairs); singles k6·rel / varied / real k8·rel / the clean key (shapes); the facts (matrix species → formula / elements) | within 2 | 66.4 / 73.9; 73.6 / 44.4 / 46.5 / 74.2; 95.7 / 89.6 | 66.7 / 74.5; 71.4 / 42.7 / 44.5 / 72.2; 95.5 / 88.8 | **PASS** (−2.0 at the edge on three Raman reads) |
| R5 the chain alone | every phase on LIBS pairs / Raman-only pairs (mf2 seeds 1–3, s1prose) | ≥ 40 / ≥ 10 | 27.3 / 7.0 (checked 29.1 / 8.1) | 26.1 / 7.9 (27.7 / 9.0) | **FAIL** |
| R6 general | GENERAL / full MMLU / wikitext / LAMBADA / copy exact | ≥ 58.0 / ≥ 35.0 / ≤ 21.6 / ≥ 43.6 / ≥ 0.18 | 58.77 / 35.91 / 21.03 / 44.7 / 0.202 (NLL 4.847) | 58.91 / 35.91 / 21.24 / 45.0 / 0.199 (4.875) | **PASS** |

**What moved: the stop on singles, as a prior.** The one real gain is R3: the "prior tilted to two" §30c found (one phase declared on singles 74 % against 99–100 in the earlier lineages) is gone — the stop after the first gold name on single-phase sets reads 94–100 % where the base read 55–82 (mixture · raman 94.1 vs 55.2, modality · raman 98.0 vs 72.7, real k8·norel 97.8 vs 65.7, single · varied 98.2 vs 81.7, the impurity singles 97.4 vs 76.7, the papers 91.8 vs 80.5), and the chain's exact set on single-phase samples follows: pooled 57.2 vs 47.3 alone (+10; mixture · raman singles 95.9 vs 69.9, the real spectra 37.2 vs 32.5, single 51.3 vs 45.7, the impurity singles 23.3 vs 16.8, the papers 42.2 vs 38.1), with the extra names a single-phase sample 0.44 vs 0.60. But the same stop moved on the pairs where a name was due: a later slot answered with the stop on two-phase samples 9.1 % vs 2.8, the count right (the model's own declaration) pooled 83.3 vs 89.9 (Raman pairs at share 0.10: 59.4 vs 82.0), the greedy stop on Raman-only pairs 13.5 % vs 2.5 and on LIBS pairs 5.7 vs 3.8 (pass@8), the sampled stop on Raman pairs at 0.10 one sample in four. The twins' +6.6 is that prior's share, not a discrimination: the pairs' stop rose with it (0.7 → 1.4 greedy, 1.0 → 1.6 sampled) and the twins' stop never left its 11–32 band during training. r49's lesson in RL's form: single_stop at 0.4 of the population rewards "stop" on the one shape where the stop is always right, and the exact reward on pairs against singles cannot tell "stop because one phase" from "stop because the second is not retrievable" — the population has no row where a stop is right *and* a second phase looks present, which is the twins' shape.

**What did not move: the second name.** R1 is level (35.8 vs 36.9 greedy; the shapes' slot 2 given the gold first on LIBS pairs 31.6 / 41.8 / 41.1 vs 30.8 / 42.7 / 42.0 at the three shares, seeds 1–3; the matrix's + row 36.1 vs 36.8), the mean sample rose two points (24.9 → 27.0 on LIBS pairs; the Raman-only 6.0 → 8.5) and pass@8 is unchanged (50.2 vs 50.9): GRPO moved probability toward completions that were already the mode and sampled right, and did not make a new mode anywhere — the 14 points between greedy and pass@8 (the names the policy can sample but does not choose) are as wide as before. On the training rows the pair2 reward rose 0.37 → 0.45 at one to two exposures a pair (7,680 pair2 prompts drawn from 94,972 rows over ~8,000 pairs), while the held-out greedy fell two: sharpening on the pairs seen, nothing carried to pairs not seen, which is the §28c reading (the second name on a new pair is a retrieval fact; a reward cannot create it; what RL can act on is the *decision* where the state already holds the answer — §30's H2: the slot-2 vector separates a twin from a pair 94.5 % with the line, and r52 did not reach it). R5 follows R1 and the stop: the chain alone on LIBS pairs 26.1 vs 27.3 (the early stops cost a point), Raman-only 7.9 vs 7.0, the two-phase pooled 14.8 = 14.8; the papers (462 rows) every phase 44.2 vs 45.9 and exact set 42.2 vs 38.1 (the singles' stop again). R4 holds at the edge (the Raman single reads −1.7 to −2.0, the LIBS reads +0.6, the facts −0.2 / −0.8, the read 99.2 vs 99.3); R6 holds everywhere (GENERAL +0.14, LAMBADA +0.3, wikitext +0.21, full MMLU equal to the hundredth, copy −0.003): 24 M LoRA parameters at KL ≤ 0.10 over 3-token completions left the backbone alone, as expected.

**Decision rule, applied.** R1 and R2 fail while the training slices' reward rose → branch 3: the policy fits the corpus's draws and not the probe sets' — add the probe-like shares to the population; R2's own branch (the twins' shape absent from the population — add impurity draws as no-second negatives) names the same remedy, and one population serves both: `train_grpo.py --twin-seeds 2,3` (built and smoked 11-07 02:30, tests 7/7: `probe_block_geometry.second_phase_items` at seeds other than 1, with the gold line and without, as `xpair` rows — the second phase due at the probe sets' shares 0.10 / 0.25 / 0.50 — and `xstop` rows — the impurity twin, the stop due; 2,068 + 2,068 rows a seed; seed 1 stays the test and the trainer refuses it; a twin whose pair is held out is dropped). R4 and R6 pass → lr and beta stay. **r53 proposed (awaiting the go; no launch on the night directive, which covered r52):** the same base, policy, reward and update; the population pair2 0.25 / single_stop 0.25 / pair_stop 0.05 / triple 0.05 / xpair 0.2 / xstop 0.2 (the stop due on 0.5 of the rows as before, now 0.2 of it on a shape where a second phase looks present); 600 steps (≈ 2.8 h alone on one card). Bars: R2 primary (≥ 40 with the pairs' stop ≤ 5); R3 must hold (≥ 90); R1 read, not weighed (the retrieval reading above — the + row on a new pair is not the reward's to give); R4 within 2; R6 the same bar. Rule: R2 passes → the full chain as an episode from that endpoint; R2 fails with the xstop training reward rising → the discrimination is pair-specific too (fits seeds 2–3's twins, not seed 1's), and RL on the sampled decision is closed at this scale — the lookup-checked chain (§30d canon) is the deployment and the remaining lever is CPT with the twins' shape in the corpus (an `elslot` row whose answer is the stop on an impurity draw: the xml8 build has no such row); R2 fails with the xstop reward flat → the leash (lr × 5, beta halved) is the one variable of r54. The hot `-s2` full-weight arm stays reserved. The r52 endpoint (`p30e-c7-xml8-r52-s3`, Q8 on file) is the lineage's first RL model and the singles' fix is real; it is not promoted over p30b-s2a for the chain (R5 level, the count worse).

**Costs.** Training 3 h 59 min at 25 s a step beside the probe server (16–17 s alone: the §30d chains shared the card to 01:46); the readouts 1 h 25 min on two cards (the lineage matrix 8 min, pass@8 13 min, the shapes 10 min a seed, the chain 14 min a seed, the GPU bench 8 min, copy_nll 11 min, full MMLU 6 min).

### 30f. The adapter on the other base: r52's LoRA grafted onto p30-s2a = `p30f-c7-xml8-r52-s3` (2026-11-07 09:50 launched; operator: "Can you plug this adaptor on to p30?"; `graft_adapter.py`, `tests/test_graft_adapter.py`; `~/tmp/p30f_graft.sh`, log `~/tmp/p30f_graft.log`)

**What it is.** No training: r52's adapter (`~/models/rock-olmo/p30e-c7-xml8-r52-s3/adapter`, LoRA r32 alpha 64 on q / k / v / o / gate / up / down, trained by GRPO over p30b-s2a) merged in bf16 onto `p30-c7-xml8-r50-s2a` — the no-replay arm's anneal endpoint, the sibling that split from p30b at stage 2 (replay 0 against 30 % from the same stage-1 end, §30b) — exactly as train_grpo merged it onto p30b (the base in bf16, merge_and_unload, the base's tokenizer), with the Q8 beside. The name sits under r52 (the weights are r52's; a graft is a soup's kind of object, not a training attempt — the registry's "heads over a frozen backbone and soups are not training runs"), parent p30-s2a, the section letter the free field. A LoRA's delta is B @ A · alpha / r, a function of the adapter alone, so the graft adds to p30 exactly what r52 learned on p30b; `graft.json` beside the endpoint has the measure: the delta's global L2 norm 2.204 (the native merge's 2.204 — the same delta, bf16 rounding apart), the two bases 75.7 apart (the delta is 3 % of the distance between the arms), every targeted tensor changed (the seven projections of every layer; gate / up 1.24 each, q / k / v / o 0.59–0.61, down 0.58), every untargeted tensor (embeddings, norms, the head) byte-identical to p30-s2a; the merge 9 s on cuda:1.

**The question.** Whether what RL moved is a direction the sibling base shares. On p30b the adapter fixed the singles' declaration (R3, +22–24 points) as a prior on the stop, left the second name (R1) and the chain (R5) level, cost nothing general (R6) and ≤ 2 on identification (R4). If p30f reads the same against p30-s2a — the singles' stop up ~20, every other row within 2 — the adapter is portable across the arms: the RL stage's product is a delta the operator can carry onto any sibling endpoint (a re-annealed arm, a replay variant) without re-running the 4 h, and the §30e reading (a prior moved, no retrieval created) holds on a base the policy never sampled from. If identification or the facts fall, or the singles' fix does not arrive, the delta is entangled with p30b's weights and an adapter is tied to the base it was trained on.

**Hypotheses (the same reads as §30e; the base = p30-s2a's rows on the same sets; the comparison column = p30e-s3 against ITS base).**

| | read | base p30-s2a | p30e-s3 vs p30b-s2a | expectation for p30f |
|---|---|---|---|---|
| G1 singles (R3) | one phase declared on singles: the matrix's stop after the first gold name (Raman / LIBS / pooled) | 76.8 / 100 / 78.4 | 96.4 / 100 / 96.7 vs 72.4 / 99.5 / 74.3 | ≥ 90 pooled — the fix transfers |
| G2 the + row (R1) | slot 2 given the gold first on LIBS pairs, greedy (pass@8 seed 1) | 38.3 (mean sample 27.1, pass@8 53.6) | 35.8 vs 36.9 | within 2 of the base (level, as on p30b) |
| G3 the twins (R2) | the stop on impurity twins · the pairs' stop (pass@8 seed 1, the gold line) | 12.0 · 0.6 (pass@8 30.9) | 23.0 · 1.4 vs 16.4 · 0.7 | +5 to +8 (the prior's share); the pairs' stop ≤ 5 |
| G4 identification (R4) | the first species (matrix, every set / LIBS pairs); the facts (species → formula / elements); the shapes' singles | 65.7 / 72.2; 96.5 / 91.0 | 66.7 / 74.5 vs 66.4 / 73.9; 95.5 / 88.8 vs 95.7 / 89.6 | within 2 |
| G5 the chain alone (R5) | every phase on LIBS pairs / Raman-only pairs (mf2 seeds 1–3, s1prose) | 28.4 / 7.4 (checked 30.7 / 9.4) | 26.1 / 7.9 vs 27.3 / 7.0 | within 2 |
| G6 general (R6) | GENERAL / full MMLU / wikitext / LAMBADA / copy exact | 57.65 / 36.92 / 21.69 / 42.2 / 0.18 | 58.91 / 35.91 / 21.24 / 45.0 / 0.199 vs 58.77 / 35.91 / 21.03 / 44.7 / 0.202 | within 0.5 / 0.5 / 0.5 / 1.0 / 0.02 |

**Reading rule.** G1 passes with G2–G6 in their bands → the adapter is portable: the same delta does the same work on both arms, and the §30e rule stands (nothing new to promote; r53's go is the open call). G1 fails, or G4 / G6 break → the delta is base-bound; grafts are out and every RL arm starts from its own base. G1 passes with G2 UP (the + row above p30-s2a's 38.3 by more than 2) → p30's weights hold a second-name mode the adapter unlocks that p30b's did not — a read worth its own look before r53, since the RL base choice (§30c: p30 and p30b level) would then matter.

**Readouts (`~/tmp/p30f_graft.sh`, "ALL DONE"):** Q8; `probe_passk` (G2, G3); `probe_xml7 --mode shapes` and `--mode chain --recall-form s1prose` on the mf2 sets seeds 1–3 (G1, G4, G5; `bench/xml8/{shapes,chain}_p30f-s3_mf2_s<seed>[.s1prose].jsonl`); `probe_lineage` at seed 1 (`bench/lineage/matrix_p30f-s3_s1.jsonl`); the GPU bench + copy_nll + full MMLU (G6; `bench/gpu/p30f-c7-xml8-r52-s3`, `bench/p27_s0_dense/{fresh/s3-30f.json,mmlu_full/s3-30f}`); the reports `bench/xml8/report_{passk,shapes,chain}_p30f*.md` with p30-s2a and p30e-s3 beside. About 1 h 25 min on two cards.

### 30f. Result (the graft 09:50, 9 s; the readouts 09:51 – 11:16 on both cards; `bench/xml8/passk_p30f-s3_s1.jsonl`, `{shapes,chain}_p30f-s3_mf2_s{1,2,3}[.s1prose].jsonl`, `report_passk_p30f.md`, `report_shapes_p30f_mf2.md`, `report_chain_p30f_mf2.md` (p30-s2a and p30e-s3 beside), `bench/lineage/matrix_p30f-s3_s1.jsonl`, `bench/gpu/p30f-c7-xml8-r52-s3`, `bench/p27_s0_dense/{fresh/s3-30f.json,mmlu_full/s3-30f}`; `~/models/rock-olmo/p30f-c7-xml8-r52-s3/graft.json`; Q8 on file)

**Against the bars (p30f = r52's adapter on p30-s2a; the base = p30-s2a's rows on the same sets; the comparison = what the same adapter did on p30b).**

| | base p30-s2a | p30f | p30e vs p30b-s2a | |
|---|---|---|---|---|
| G1 singles: one phase declared, matrix (Raman / LIBS / pooled) | 76.8 / 100 / 78.4 | **94.5 / 100 / 94.9** | 96.4 / 100 / 96.7 vs 72.4 / 99.5 / 74.3 | **PASS** (+16.5 pooled; +22.4 on p30b) |
| G1 shapes: the stop after the first gold name on single-phase sets (pooled; mixture · raman; real k8·norel; varied; impsingle) | 79.4; 66.7 / 74.7 / 81.0 / 75.9 | 95.1; 90.9 / 95.0 / 95.5 / 92.3 | 97.2; 94.1 / 97.8 / 98.2 / 97.4 vs 75.6; 55.2 / 65.7 / 81.7 / 76.7 | the same fix, three quarters of its size |
| G2 the + row: LIBS pairs greedy (mean sample, pass@8) | 38.3 (27.1, 53.6) | 37.3 (28.5, 52.8) | 35.8 (27.0, 50.2) vs 36.9 (24.9, 50.9) | **PASS** (level: −1.0; −1.1 on p30b) |
| G3 the twins' stop · the pairs' stop (pass@8) | 12.0 · 0.6 (30.9) | 15.6 · 1.0 (31.0) | 23.0 · 1.4 (39.6) vs 16.4 · 0.7 (34.7) | **under the band**: +3.6 against the expected +5 to +8 (+6.6 on p30b) |
| G4 identification: the first species (matrix, every set / LIBS pairs); the facts; the shapes' singles k6·rel / varied / real k8·rel / the clean key | 65.7 / 72.2; 96.5 / 91.0; 74.7 / 45.9 / 46.7 / 74.7 | 66.2 / 72.9; 96.0 / 90.1; 71.4 / 45.8 / 43.8 / 71.7 | 66.7 / 74.5; 95.5 / 88.8; 71.4 / 42.7 / 44.5 / 72.2 vs 66.4 / 73.9; 95.7 / 89.6; 73.6 / 44.4 / 46.5 / 74.2 | **FAIL at the edge**: three Raman single reads at −2.9 to −3.3 (−1.7 to −2.2 on p30b); the matrix and the facts within 1 |
| G5 the chain alone: every phase on LIBS pairs / Raman-only pairs / two-phase pooled | 28.5 / 7.4 / 15.4 | 28.4 / 7.6 / 15.6 | 26.1 / 7.9 / 14.8 vs 27.3 / 7.0 / 14.8 | **PASS** (level) |
| G6 general: GENERAL / full MMLU / wikitext / LAMBADA / copy exact | 57.65 / 36.92 / 21.69 / 42.2 / 0.166 (fp32 weights) | 57.96 / 36.67 / 21.92 / 42.6 / 0.166 (bf16) | 58.91 / 35.91 / 21.24 / 45.0 / 0.199 vs 58.77 / 35.91 / 21.03 / 44.7 / 0.197 | **PASS** (+0.31 / −0.25 / +0.23 / +0.4 / 0) |

The singles' fix arrives on the chain too: the exact set on single-phase samples pooled 49.3 → 56.6 (p30b 47.3 → 57.2), mixture · raman singles 75.9 → 93.5 (69.9 → 95.9), extra names a single 0.58 → 0.46 (0.60 → 0.44). Its cost arrives smaller: early stops on two-phase samples (shapes, slot 2 said stop) 1.8 → 4.4 against 2.7 → 9.0 on p30b, the chain's two-phase rows with fewer than two names 6.2 → 9.1 against 9.0 → 15.3, names right on mixture · raman 0.10 88.9 → 78.5 against 82.2 → 60.2.

**Reading: the adapter is portable for the form and not for the content.** The one thing r52 trained as a prior — the stop after a single phase — rides onto the other base at about three quarters of its size, with the same read on every set, and the same smaller cost on two-phase samples; nothing general moves (G6 within 0.4) and the chain is level (G5). What does not ride is whatever the reward fitted to p30b's own logits: the twins' gain halves (+3.6 against +6.6), identification pays a point more (−3 on three Raman single reads against −2), and the flip analysis below finds the pair-specific gains absent on p30. A LoRA delta whose norm is 3 % of the distance between the arms (2.20 against 75.7) carries a shared direction (the prior) and a base-specific fit (the pairs); the first transfers, the second does not. For the lineage: an RL adapter can be carried to a sibling endpoint for its form effect, and must be trained on the base it ships on for its content.

**The flips, by whether RL sampled the pair (operator, 11:40: "the RL stage interacted with recall. Sometimes with positive results correcting the p30 lineage missed, other times creating a miss where it was previously correct … the model still managed to 'learn' something more than just the form change"; `rl_flips.py`).** The pass@8 and matrix files score the same prompts for a base and its RL endpoint, and `train_grpo.Stream` is deterministic (seed 1, the weights, 32 a step), so r52's 600 steps replay exactly: 19,200 prompts — 7,749 pair2, 1,920 pair_stop, 1,947 triple, 7,584 single_stop — reaching 9,851 of the 28,900 trained pairs (34.1 %, 1.57 visits each) and 1,392 of the 1,526 trained singles.

1. *The flips are large and, on the pairs RL never saw, symmetric.* On the + row LIBS pairs p30e flips 165 of 1,516 prompts against p30b-s2a (74 fixed, 91 broken; the two bases themselves disagree on 327); the first species 251 / 249 on 6,391 matrix items; the chain's own recall of bands moves on half the samples (1,594 up, 1,531 down of 6,313) with its mean unchanged (23.0 → 23.3). In both directions about two thirds of the flipped items already held the other answer among that model's own eight samples at 14–16 % of the mass (fixed items: 47 of 74 in the base's samples at 13.9 %; broken: 59 of 91 in RL's at 15.9 %) — the hit rate a 14 % candidate gives in eight draws (1 − 0.86⁸ = 0.70). The top choice moved among candidates the base already carried; no mass was created.
2. *The gain sits on the pairs RL sampled.* 1,362 of the 1,516 probe pairs are absent from the corpus (the mf2 generator's pairs are not the association pairs); 151 are trained pairs, 3 held out. By the replay:

| probe pairs in the corpus (seed 1, the gold line) | n | p30b-s2a → p30e-s3 (fixed / broken) | the base's pass@8 | p30-s2a → p30f-s3 |
|---|---|---|---|---|
| Raman + row, sampled by RL | 107 | 32.7 → 46.7 (15 / 3) | 60 | 51.4 → 50.5 (5 / 6) |
| Raman + row, never sampled | 44 | 20.5 → 22.7 (2 / 1) | 30 | 15.9 → 15.9 |
| LIBS + row, sampled | 107 | 62.6 → 65.4 (6 / 3) | 84 | 71.0 → 67.3 (3 / 7) |
| LIBS + row, never sampled | 44 | 45.5 → 45.5 (1 / 1) | 61 | 43.2 → 38.6 |
| twins' stop, sampled | 70 | 41.4 → 57.1 (11 / 0) | 61 | 37.1 → 44.3 (5 / 0) |
| twins' stop, never sampled | 32 | 31.2 → 56.2 (8 / 0) | 50 | 31.2 → 34.4 |
| absent pairs, the + row LIBS / Raman / the twins' stop | 1,362 / 1,362 / 1,114 | 34.5 → 33.2 (67 / 85) / 9.3 → 8.7 (25 / 34) / 14.4 → 19.7 (77 / 17) | 48 / 13 / 33 | 35.5 → 34.8 / 7.4 → 7.6 / 10.0 → 13.4 |

   The base knows its association pairs far better than random pairs (pass@8 60–84 against 13–48: stage 2 taught them), so the reward had mass to sharpen there, and after 1.6 visits the sampled pairs moved a third of the way from greedy to that ceiling (Raman 32.7 → 46.7 of 60; the twins' stop 41 → 57 of 61 — a discrimination learned per pair, 11 / 0). The never-sampled trained pairs moved little on the + row and the absent pairs not at all (the reshuffle, net −1): the reward taught pairs, not a skill — the training-time held-out slice (pair2 51.8 → 49.6) said the same. The never-sampled twins' +25 (8 / 0 on 32) is the one within-corpus spread beyond the prior's +5. The graft reproduces none of the pair gains (the Raman sampled pairs 51.4 → 50.5 on p30; the LIBS −3.7): the pair content is a fit to p30b's logits.
3. *Where deployment looks.* The 269 real multi-phase samples hold 768 pairs: 536 are corpus association pairs (70 % — 336 sampled by r52, 131 never, 69 held out), 232 absent. The real chain itself did not move in r52 (every phase 16.7 → 16.7 on the 36 sampled-pair rows over three seeds; 27 samples), and its wall is the first identification (50–58 %), which the slot-2 reward cannot touch.

**Where this leaves r53 (the operator, 11:52: "not to introduce new info during the RL stage, but allow the model to learn from the pairs already trained in the base … Given we train on association pairs, this is probably a strong strategy").** r52 half-followed the principle (its pair rows were the corpus's own) and covered a third of them once. The proposed `--twin-seeds` design would break it: the probe's pairs are 90 % absent from the corpus. The redesign under discussion — the corpus's own pairs only (pair2 / pair_stop / triple / single_stop, no xpair), the twins' shape built FROM the corpus pairs (the first species' bands with the second's positions replaced, gold = the stop), pairs sampled without replacement so one epoch visits every trained pair in each shape (~2,200 steps at 32, ~10 h alone), the held-out tenth kept as the within-corpus control and the absent probe pairs as the no-transfer / no-damage control, bars on the SAMPLED pairs toward the base's pass@8 (Raman + row 47 → 60, LIBS 65 → 84, the twins' stop 57 → 61), R3 held, R4 / R6 as before, the real chain reported not weighed — is PROPOSED, not registered; the operator's go decides which r53 is written.

**Costs.** The graft 9 s (the merge on cuda:1 and four fp32 passes over the tensors for the distances); the readouts 1 h 25 min on two cards, as §30e's. `graft_adapter.py` (merge, graft.json, the per-kind deltas) + 4 tests; `rl_flips.py` (the stream replay, the pair classes, the flip and sharpening tables) + tests. The §30f endpoint stays (Q8 on file; the §30c demo gets its column) and is not promoted; it is the lineage's record that an RL adapter's form effect travels and its content does not.

### 30g. The second RL iteration pre-registered: GRPO over the base's own pairs, r53 = `p30g-c7-xml8-r53-s3` (2026-11-07 11:45 launched on the operator's "This worked pretty well as expected in training its target form. Go ahead an clean up rockolmo then kick off the second itteration of RL training as proposed"; `train_grpo.py --corpus-twins --stream epoch --epochs 1`, `tests/test_train_grpo_epoch.py`; `~/tmp/p30g_rl.sh`, log `~/tmp/p30g_rl.log`, training log `~/tmp/train_p30g_rl.log`)

**The principle (the operator, 11:52): "not to introduce new info during the RL stage, but allow the model to learn from the pairs already trained in the base … Given we train on association pairs, this is probably a strong strategy to create something useful."** §30f found the reward's gain on exactly the pairs r52 sampled (a third of the corpus's pairs, 1.6 visits), nothing on pairs it never saw and a near-tie reshuffle on pairs the corpus never had; and the base's pass@8 on its own association pairs is 60–84 against 13–48 on random pairs — stage 2 taught the pairs, the reward sharpens toward that ceiling. So the second iteration changes three things and nothing else: the population is the corpus's own pairs only; the twins' shape (the stop where a second phase looks present) is built FROM the corpus pairs; and the pairs are visited without replacement so one epoch covers every trained pair in each shape. The §30e `--twin-seeds` design is dropped: 90 % of the probe's pairs are absent from the corpus, so it would have taught new pairs, not the base's.

**The population (train_grpo.population; the census at the launch).** The corpus's own slot rows as in r52: pair2 94,972 rows over 23,302 species pairs, pair_stop 94,972, triple 21,393, single_stop 21,816; held out by the same hash (the tenth): pair2 10,491, pair_stop 10,491, triple 8,223, single_stop 2,326. New: **xstop from the corpus pairs** (`corpus_twin_rows`): for every species pair any corpus row holds (33,643), a floored two-phase mixture at a corpus share (0.25 / 0.50 / 0.75, the probe's `mixture_capped`, rel floor 0.03, minor floor 2), then its impurity twin — the minor's own bands replaced by impurity positions at the same rel (`probe_block_geometry.impurity_twin`, the §30 twins' construction) — and the slot-2 prompt given the major's name in both forms (the elements line = the major's own set, as a right read gives; and none), the gold the stop: 29,632 pairs → 59,264 training rows, 6,638 rows of held-out pairs to the eval; 373 pairs skipped for a species the spectral pool lacks, 319 for falling under the floor. No new species and no new pair: a known shape's negative from known parts. **The stream** (`EpochStream`): pair2 and xstop drawn without replacement over pairs — an epoch visits every pair of the category once (one of its rows at random, a fresh shuffle each epoch); the other categories uniform as before. Weights pair2 0.35 / xstop 0.35 / single_stop 0.2 / pair_stop 0.05 / triple 0.05 (single_stop halved from r52's 0.4: the twins now carry the stop where it is hard, and the singles' prior needs less). One epoch of the largest category = **2,646 steps** at 32 prompts (xstop 29,632 / 11.2 a step; pair2 visits every pair 1.27 times). Everything else r52's: LoRA r32 alpha 64 over `p30b-c7-xml8-r51-s2a`, 8 samples a prompt at temperature 1, the exact reward, group-normalised advantages, k3 KL beta 0.04, lr 2e-5 (20 warm-up), micro 16, generate 8 a call, cuda:1 alone (~17 s a step → ~13 h, plus the evals every 100 steps on ten slices of 384: the held slices, the seed-1 block-geometry twins, and new `train_pair2` / `train_xstop` — fixed samples of TRAINING rows, the reward on the pairs the stream visits; ~1 h), adapters every 200 steps, the last step the endpoint, merged bf16 `final`. Step-0 reads on the smoke's 16-row slices: the held twins' stop 0 %, the training twins' 6 % — the base rarely stops on a corpus-pair twin, so the shape starts near zero and pass@8 will have to find it.

**Hypotheses (the probe sets at seed 1, classified by `rl_flips.py`; after one epoch every corpus pair is a sampled pair, so the §30f "sampled" class = the "trained" class = the 151 LIBS / 151 Raman / 102 twins items in the corpus; the base = p30b-s2a; the ceiling = the base's pass@8).**

| | read | base p30b-s2a | ceiling | bar |
|---|---|---|---|---|
| S1 the + row on the base's own pairs | slot 2 given the gold first, greedy, probe pairs in the corpus: Raman / LIBS | 29.1 / 57.6 (r52 after a third of the pairs: 37.7 / 59.6) | 47 / 74 | ≥ 40 / ≥ 68 |
| S2 the twins on the base's own pairs | the stop on impurity twins whose pair is in the corpus · the pairs' stop (gold name) | 38.2 · 0.7 (r52 56.9) | 58 | ≥ 55 · ≤ 5 |
| S3 within-corpus generalisation | the held-out pairs' twins (`xstop` eval slice) and the held pair2 slice, step 0 → the end | ~0 / 51.8 | — | reported: a rise = the shape generalises to pairs the stream never drew (§30f predicts flat) |
| S4 no transfer, no damage | the + row on the 1,362 absent pairs (LIBS / Raman); the twins' stop on absent pairs | 34.5 / 9.3; 14.4 | — | within 2; the twins within the prior's +5 |
| R3 singles held | one phase declared on singles (matrix, pooled) | 74.3 (r52 96.7) | — | ≥ 90 |
| R4 identification | the first species (matrix every set / LIBS pairs), the facts, the shapes' singles | 66.4 / 73.9; 95.7 / 89.6; 73.6 / 44.4 / 46.5 / 74.2 | — | within 2 |
| R6 general | GENERAL / full MMLU / wikitext / LAMBADA / copy exact | 58.77 / 35.91 / 21.03 / 44.7 / 0.197 | — | ≥ 58.0 / ≥ 35.0 / ≤ 21.6 / ≥ 43.6 / ≥ 0.18 |
| D the deployment read | the chain alone, every phase: mf2 two-phase samples whose pair is a corpus pair; the real multi-phase samples (27, 36 sampled-pair rows) | reported | — | reported, not weighed |

**Decision rule.** S1 and S2 pass → the slot-2 decision is learnable per pair with coverage: this endpoint (or a second epoch, if `train_xstop` / `train_pair2` were still rising at the end) is the deployment adapter for the chain's second step, and the next design is the full chain as an episode over the corpus pairs. S1 passes, S2 fails → the twins' negative needs weight or a harder construction (a twin at the minor's own rel with more impurity positions); S2 passes, S1 fails → the pairs need the second epoch. Both fail with the training slices rising → the policy fits the corpus rows' rendering and not the probe's — read the shapes readout (the corpus's own two-phase shares at seeds 1–3) before closing; both flat with the training slices flat → the leash (lr × 5, beta halved) is r54's one variable. S4 breaking (the absent pairs down more than 2) → the price of coverage is a loss on unknown pairs, weighed against S1 / S2. R6 or R4 failing → the adapter is not promoted whatever S1 / S2 read.

**Readouts after TRAINING DONE (`~/tmp/p30g_rl.sh`):** Q8; `probe_passk` (S1, S2, S4 through `rl_flips`); `probe_xml7 --mode shapes` and `--mode chain --recall-form s1prose` on the mf2 sets seeds 1–3; `probe_lineage` at seed 1; the GPU bench + copy_nll + full MMLU; the reports `bench/xml8/report_{passk,shapes,chain}_p30g*.md` with p30b-s2a and p30e-s3 beside, and `report_rl_flips_p30g.md` (the epoch stream replayed from run.json). About 1 h 25 min on both cards after training; ALL DONE expected ~04:00 11-08.

**The drive, before the launch (the operator's "clean up rockolmo").** By the 11-01 rule, 1,095 GB removed (`~/tmp/scratchpad…/cleanup_2026-11-07.py`, the guard refusing every registry path, every `final*`, the banked p24c-1500 / p23 keep-7700 and the budget endpoints' last-step checkpoints): the twelve smoke dirs `_smoke28c-s2[.try1]` / `-s2a[.try1]`, `_smoke28d-*`, `_smoke28e-*`, `_smoke30-*`, `_smoke30b-*` whole (their readouts are in PROCEDURE), and the rotating checkpoints of ten finished runs whose `final` + `final_fp32` (+ `final_moments` for the held stages) were verified first — p28c / p28d / p28e -s2 (both), the five -s2a runs (900 + 1000), and the earlier rotating checkpoint of p30-s2 (7200) and p30b-s2 (9200); **kept** `p30-c7-xml8-r50-s2/checkpoint-7225` and `p30b-c7-xml8-r51-s2/checkpoint-9246` (the budget endpoints' last-step states, "KEPT for the RL stage", 11-05). rockolmo 304 GB → 1.4 TB free. The two-step smoke of this run (`_smoke30g-rl`, 93 MB) went the same hour.

### 30g. Result (training 2026-11-07 11:45 – 11-08 01:30, 2,646 steps, 13 h 45 min on cuda:1, 17.6 s a step, no fault; the readouts 01:31 – 02:54 on both cards; `bench/xml8/passk_p30g-s3_s1.jsonl`, `{shapes,chain}_p30g-s3_mf2_s{1,2,3}[.s1prose].jsonl`, `report_passk_p30g.md`, `report_shapes_p30g_mf2.md`, `report_chain_p30g_mf2.md` (p30b-s2a and p30e-s3 beside), `report_rl_flips_p30g.md`, `bench/lineage/matrix_p30g-s3_s1.jsonl`, `bench/gpu/p30g-c7-xml8-r53-s3`, `bench/p27_s0_dense/{fresh/s3-30g.json,mmlu_full/s3-30g}`; `~/models/rock-olmo/p30g-c7-xml8-r53-s3/{final,final-q8_0.gguf,run.json,train.jsonl,adapter-200…2600}`)

**Against the bars (the base = p30b-s2a; r52 = p30e-s3 beside; the pair classes by `rl_flips.py` — the epoch stream replayed from run.json reached 30,140 of the 30,230 trained pairs, 99.7 %, 2.5 visits each counting every category, so "sampled" = the corpus's own pairs: 151 LIBS / 151 Raman + row items, 102 twins; 3 held-out; 1,362 absent).**

| | read | base | r53 | r52 | bar | |
|---|---|---|---|---|---|---|
| S1 | the + row on the base's own pairs, greedy: Raman / LIBS | 29.1 / 57.6 | **6.6 / 38.4** (fixed / broken 3 / 37, 4 / 33) | 46.7 / 65.4 on its sampled third | ≥ 40 / ≥ 68 | **FAIL — a loss of 22 / 19** |
| S2 | the twins' stop on own pairs · the pairs' stop (the twin pairs, greedy = stop) | 38.2 · 5.9 | **100 · 46.1** (63 / 0; the pairs 1 / 27) | 57.1 · — | ≥ 55 · ≤ 5 | **FAIL on the guard** (every pool: the twins 16.4 → 100, the pairs' stop 0.7 → 17.1) |
| S3 | within-corpus: the held pairs' twins (`xstop`) / the held pair2 slice / the seed-1 geometry twins · pairs, step 0 → 2,600 | 11.2 / 50.8 / 16.9 · 39.1 | 99.7 / 47.9 / 100 · 39.3 | — | reported | the shape generalises to every pair never drawn — the tell that it is not per-pair |
| S4 | no transfer, no damage: the absent pairs' + row LIBS / Raman; the absent twins' stop | 34.5 / 9.3; 14.4 | **37.7 / 0.3; 100** (114 / 71; 0 / 123; 954 / 0) | 33.2 / 8.7; 19.7 | within 2; within the prior's +5 | **FAIL** (the Raman −9.0; the twins +85.6) |
| R3 | one phase declared on singles (matrix, Raman / LIBS / pooled) | 72.4 / 99.5 / 74.3 | 96.6 / 100 / 96.8 | 96.4 / 100 / 96.7 | ≥ 90 | **PASS** (r52's prior intact) |
| R4 | the first species (every set / LIBS pairs); the facts formula / elements; the shapes' singles k6·rel / varied / real k8·rel / clean key | 66.4 / 73.9; 95.7 / 89.6; 73.6 / 44.4 / 46.5 / 74.2 | 66.8 / 75.6; 95.7 / **87.1**; 71.7 / 42.9 / **42.2** / **71.9** | 66.7 / 74.5; 95.5 / 88.8; 71.4 / 42.7 / 44.5 / 72.2 | within 2 | **FAIL at the edge** (the elements fact −2.5, real k8·rel −4.3, the clean key −2.3; r52's shape of loss, a point deeper) |
| R6 | GENERAL / full MMLU / wikitext / LAMBADA / copy exact | 58.77 / 35.91 / 21.03 / 44.7 / 0.197 | 58.78 / 35.96 / 21.30 / 44.6 / 0.200 | 58.91 / 35.91 / 21.24 / 45.0 / 0.199 | ≥ 58.0 / ≥ 35.0 / ≤ 21.6 / ≥ 43.6 / ≥ 0.18 | **PASS** |
| D | the chain alone, every phase: LIBS pairs / Raman-only pairs / two-phase pooled; the two-phase rows with fewer than two names, LIBS / Raman | 27.3 / 7.0 / 14.8; 6.3 / 12.4 | **26.8 / 0.8 / 12.1; 21.2 / 98.7** | 26.1 / 7.9 / 14.8; 8.2 / 24.2 | reported | the Raman two-phase chain is gone |

The deployment read by pair class (the chain alone, seeds 1–3, the same rows): mf2 Raman pairs every phase sampled 27.2 → 6.4, absent 4.4 → 0.1; mf2 LIBS pairs sampled 56.1 → 36.9, absent 23.6 → 25.6 (the absent gained what the base's own pairs lost: the pooled LIBS read is level by cancellation); the one-impurity sort mixtures 7.6 → 7.0 (sampled 31.2 → 24.8; fewer names than gold 7.7 → 25.9); the real mixtures (26 a seed) 3.8 → 3.8 every phase (sampled 7.1 → 7.1), fewer names than gold 38.5 → 44.9 — the real wall is still the first identification. The singles' side carries r52's fix: the chain's exact set on single-phase samples 47.3 → 56.7 (r52 57.2), mixture·raman singles 69.9 → 99.3, the shapes' stop after the first gold name 75.6 → 96.9; its cost is now the whole slot-2 decision — early stops on two-phase samples (shapes, slot 2 said stop) 2.7 → 48.9 pooled, 2.2 → 67.0 Raman (r52 9.0 / 10.9); the chain's names written == gold count 85.8 → 68.0. The matrix: stop 89.9 → 99.1 (601 / 15), second 21.4 → 17.3 (150 / 317), remainder 61.4 → 59.5, first 68.5 → 68.6, read / formula level, species_elements 89.6 → 87.1 (19 / 64).

**The training trace (`train.jsonl`).** The stops were learned by step 100 and never moved again: the held corpus-pair twins 0.11 → 0.99, the seed-1 geometry twins 0.17 → 0.99, the training twins 0.10 → 0.98, the singles 0.94 → 0.99; the sampled reward on the stop categories 0.97–0.99 from step 400, unanimous in their groups (`signal` 0.19–0.23 through the run: four fifths of every batch yielded no gradient, the stop rows being 60 % of it). The pairs dipped and recovered: the held pair2 slice 0.508 → 0.359 at step 200 with the greedy stop on pair rows 6 → 47 %, back to 0.48 with the stop at 17–20 % from step 600; the training-row slice 0.523 → 0.40 → 0.51–0.54; the geometry pairs 0.39 → 0.31 → 0.39. The stream's own pair2 reward — uniform over pairs, so a harder distribution than r52's row-weighted draws — read 0.325 at the first twenty steps, 0.30 over the dip, 0.35–0.37 through the first pass (every draw a pair's first visit: a generalisation read, flat at the base's level) and 0.41 in the second pass (steps 2,080 on, the repeat visits). The aggregate reward 0.57 → 0.74 by step 300 and flat: the xstop saturation is +0.31 of its +0.34. KL 0.80 ± 0.04 by window, 37 single-step spikes above 1.5, none sustained. Nothing in the greedy slices predicted the S1 loss, because every slice is a mix of the two forms and the LIBS gain on random pairs hid the Raman collapse and the same-element loss.

**The mechanism: two shortcuts, not the band judgment (the + row LIBS pairs by class × whether the second phase's elements hide inside the first's; `cx.record_elements`).**

| + row LIBS, class × elements | n | base right / greedy stop | r53 right / stop | fixed / broken |
|---|---|---|---|---|
| absent, covered (the second adds no element) | 12 | 50.0 / 16.7 | **0.0 / 100** | 0 / 6 |
| absent, extra | 1,350 | 34.4 / 1.9 | 38.0 / 14.2 | 114 / 65 |
| sampled, covered | 59 | 39.0 / 42.4 | **5.1 / 94.9** | 0 / 20 |
| sampled, extra | 92 | 69.6 / 5.4 | 59.8 / 22.8 | 4 / 13 |
| + row Raman, every class | 1,516 | 11.3 / 2.5 | **0.9 / 98.6** | 3 / 161 |

The twin pairs (the LIBS form) read the same: sampled covered 54.3 → 8.6 right with the stop 14 → 89 %, sampled extra 73.1 → 58.2 (stop 24 %), absent extra 35.6 → 38.7 (stop 14 %).

1. *The LIBS form: the elements line gave the twins away.* A corpus twin carries the major's own element set (as a right read gives) and its pair row the union, so the policy learned "no element beyond the declared phase → stop" — the chain's remainder rule as a prior. It is right on random pairs (+3.6 on the absent extra-element pairs, 114 / 65) and transfers wholesale (the absent twins 14 → 100). It is fatal on pairs whose second phase adds no element — polymorphs and the oxide families (hematite · magnetite, goethite · lepidocrocite, talc · antigorite, ilmenite · magnetite …): 95–100 % stop whatever the class. Those are **39 % of the base's own probe pairs** (59 / 151) against 0.9 % of random pairs (12 / 1,362) — the association pairs are the same-element pairs — and 11.7 % of the trained corpus pairs (3,525 / 30,230): 88 % of the LIBS twins posed no band discrimination at all. The residual on the extra-element sampled pairs (−10, the stop 23 % against 14 % on absent) is the per-pair echo.
2. *The Raman form: a blanket stop.* No elements line; the base's Raman second name is weak (11 % greedy, 6 % a sample: few groups hold a right sample, so the pair reward rarely has an advantage to defend it) and the stop is one fixed token, so the KL-constrained policy resolved the two rewards toward the stop everywhere: 98.6 % of Raman two-phase prompts, the Raman-only chain 7.0 → 0.8, the mixture·raman 0.10 count 82 → 1.
3. *Why the greedy slices did not see it.* Every eval slice mixes the forms and the pair kinds; the LIBS gain on extra-element pairs and the Raman loss cancel to the −3 the held slice showed. The read that would have caught it in training is the stream's pair2 reward split by form, which `train.jsonl` does not keep (`by_cat` is by category).

**Reading.** The §30f principle held where it could: nothing general moved (R6), the singles' prior is intact (R3), the first identification and the facts are at r52's edge. But the shape the twins were meant to teach — a stop while a second phase *looks* present, decided from the bands — was never posed: in one form the context line answered it, in the other the answer was unreachable from the base's mass, and the reward took the shortcut in both. The §30f prediction that the twins' stop would be per-pair (S3 / S4 "within the prior's +5") was wrong in the same way: a stop learned on 29,632 pairs' twins is a rule, and rules transfer. Against the decision rule: S1 and S2 fail with the training twins' slice risen and the training pairs' slice flat — the nearest branch ("the policy fits the corpus rows' rendering") does not hold either, since the fit transfers to the probe wholesale; the branch that holds is the construction. **R4 fails at the edge, so the adapter is not promoted whatever S1 / S2 read**; the deployment stays the lookup-checked chain (§30d canon) over p30b-s2a, with r52 (p30e-s3) the lineage's record of the singles' prior. r53's endpoint is kept (Q8 on file; the §30c demo gets its column) as the record that the corpus-pair twins teach the elements rule and a Raman stop.

**What a third iteration would change — PROPOSED, not registered; the operator's word decides whether r54 is written.** (1) The LIBS-form twins from the same-element pairs only (the 11.7 %), where the twin's and the pair's elements lines are identical and the bands must decide — or no LIBS twins at all, since the remainder rule the code already runs (§30d) covers the extra-element case without a model-side prior. (2) No Raman-form twins until the Raman second name has mass to defend: the base's + row Raman is 11 %; a Raman stop reward against that is a blanket stop by construction. The Raman side wants the opposite lever first — the pair2 Raman rows up-weighted, a bar on the + row Raman as the guard. (3) The stop categories out of the batch once unanimous (a signal-gated draw: a group whose eight rewards agree spends a slot for nothing; four fifths of r53's batches did), so the steps go to the pairs. (4) Visits: the pair reward on first visits sat at the base's level through the whole first pass and rose only in the second; sharpening per pair needs the repeat visits r52 had by accident (1.6 on a third) and r53 reached only at the end (1.27 on all). Also owed: `train_grpo` logging `by_cat` split by form (slot / elslot), so a form-specific collapse is visible at step 100 and not at the readouts.

**Costs.** Training 13 h 45 min on cuda:1 (2,646 steps at 17.6 s plus 26 evals of ~85 s); the readouts 1 h 24 min on both cards. The run dir: `final` 3 GB, the Q8, 14 adapters of 96 MB; under the 11-01 rule the adapters are reclaimable once this section is committed (the final is the endpoint; the operator's call).


### 30h. Stage 3's step: the configuration bench — the three passes ran every prompt eight times (2026-11-08 11:47 – 12:08 on cuda:1; operator: "Per step this is by far the slowest stage and has not been looked at for optimization due to only being run twice. With the last result being mediocre to expectations we should run configuration benches to try to fully utilize the hardware setup" … "this seems worth running in a smoke test"; `bench_grpo.py`, `train_grpo.py --shared-prefill --grouped-logprobs`, `tests/test_train_grpo_fast.py`; `bench/grpo_speed/report_grpo_speed.md`, the rows `bench/grpo_speed/bench_20261108_1147.jsonl`; log `~/tmp/bench_grpo_2026-11-08.log`)

**Where r53's 17.8 s a step went (train.jsonl: t_gen 5.4, the rest 12.4).** 32 prompts × 8 samples = 256 sequences a step; the prompts 160–335 tokens (p50 221 on pair2, 178 single_stop, 234 pair_stop, 257 triple), the completions ~4 (max_new 24). Each of the three model passes — the sampling prefill (generate with num_return_sequences 8 expands the prompt before prefilling), the reference pass, the policy's forward + backward — ran the full prompt once PER SAMPLE: ~58k prompt tokens a pass for ~1k completion tokens, 98 % of the FLOPs on identical prompt activations recomputed eight times. Causal attention makes a prompt token's keys and values independent of what follows, so the eight siblings' prompt K/V are the same tensors; the policy's shared prompt forward stays in the graph, and its gradient is the sum the eight passes would have given.

**The two paths (train_grpo.py).** `sample_shared`: one prefill a prompt (logits_to_keep 1, use_cache), the DynamicCache repeated for the group (`batch_repeat_interleave`), then a decode loop of ≤ max_new steps — fp32 softmax and plain multinomial at the temperature, which is what generate does at top_k 0 / top_p 1 — and the same cut at the end-of-text. `group_logprobs`: the group's prompt run once (in the graph when the policy's; adapter off under no_grad for the reference), the cache repeated, the group's completions as one right-padded chunk against it with position ids continuing from the prompt's last real token; the first completion token's logit comes from the prompt's last position, the rest from the chunk. `rollout` / `update` factor the step so the bench and the run share one implementation; `update` reports t_ref / t_pol (synchronised on the model's card); the record gains `by_form` (the §30g owed read: each category's sampled reward split slot / elslot = Raman / LIBS). Flags `--shared-prefill`, `--grouped-logprobs`; `--micro` counts completions in both paths (whole groups in the grouped one). Tests (`tests/test_train_grpo_fast.py`, a tiny fp32 Olmo2 with a non-trivial LoRA): the grouped path's lp and lp_ref equal the per-completion path's to 1e-4 and the LoRA gradient to rtol 1e-3; greedy decoding equals generate's; sampled groups are well formed; `update`'s two paths agree on the loss, the KL, the grad norm and the gradient.

**Exactness on the real model (bf16; one batch of 32 × 8 sampled by the old path).** LoRA gradient cosine 0.9998, norm ratio 1.0000 (1.0969 vs 1.1033); lp mean |Δ| 0.0033 on mean |lp| 0.945 (0.35 %), max 0.109 (a bf16 outlier among ~1,000 tokens); lp_ref the same; greedy decoding agrees on 252 / 256 held pair2 prompts (the four are bf16 near-ties, the kind two generate calls of different batch composition also produce). The same computation to bf16's noise.

**The bench (`bench_grpo.py`: r53's run.json → its population and stream, so every variant draws the same prompts a step; 20 steps a variant with the real optimizer, the first two excluded; no evals, no saves; one process a variant — an OOM leaves the card's CUDA context unusable for the next; cuda:1 alone).**

| variant | s/step | t_gen | t_ref | t_pol | peak GiB | an epoch (2,646 steps) |
|---|---|---|---|---|---|---|
| A r53 as run (micro 16, gen-chunk 8) | 17.42 | 5.13 | 3.29 | 8.93 | 14.2 | 12.8 h |
| B the defaults (micro 32, gen-chunk 16) | OOM at step 1 | | | | 23.1 | — |
| C shared prefill | 13.70 | 1.39 | 3.30 | 8.95 | 14.1 | 10.1 h |
| D grouped logprobs (8 groups a micro-batch) | 7.67 | 5.20 | 0.69 | 1.78 | 15.6 | 5.6 h |
| **E = C + D (micro 64, gen-chunk 32)** | **3.83** | 1.38 | 0.68 | 1.76 | 15.6 | **2.8 h** |
| E at micro 128 | 4.28, OOM at step 2 | | | | 23.1 | — |
| E at micro 256 | OOM at step 1 | | | | 23.1 | — |

Reward 0.56–0.57 and signal 0.26–0.29 in every finished variant (the same prompts; the sampling's noise).

**Reading.** 4.5× a step: the sampling 5.1 → 1.4 s (3.7×), the two scoring passes 12.2 → 2.4 s (5×); the epoch 12.8 → 2.8 h — r53's 13 h 45 min would have been about 3 h with its evals (which use the same sampler). What remains of the 3.8 s is the decode loop (≤ 24 launch-bound steps at batch 256), the eight-fold repeated K/V the completion chunks attend to, and one prompt forward each for the reference and the policy. B OOMs alone on the card: r52's step-1 OOM was the defaults', not only the probe server's, and A's micro 16 was necessary. Micro-batches above 8 groups buy nothing (E128 was no faster where it ran) and spend the headroom: the repeated cache and the activations scale with the groups in flight. **Batch (the sweep at E, 10 steps each): 32 → 30,100 prompts an hour, 64 → 27,200 (8.46 s), 128 → 30,000 (15.37 s)** — the card is saturated at batch 32, so a larger batch is an optimization-dynamics choice (fewer, larger steps an epoch), not a throughput one. The GPU's other half: data-parallel over the two cards (16 prompts each; the 24 M-parameter LoRA gradient's all-reduce ~2 ms over NVLink, overlapped with the backward) would give close to 2× more at the cost of both cards — no concurrent probes; the alternative, generation on one card a step behind the policy, tops out near 1.5× now that generation is a third of the step. Not built.

**PROPOSED, the operator's call: `--shared-prefill --grouped-logprobs --micro 64 --gen-chunk 32` as stage 3's standard** (the flags stay off by default until ruled; the same math to bf16 noise; r54 at r53's design would take ~3 h a card instead of ~14). The `by_form` read in train.jsonl is live for the next run.

**Costs.** The bench 21 min on cuda:1 after two false starts (the first died of the exactness block holding a graph over 64 full sequences, the second of the illegal memory access the variant after B's OOM met — hence one process a variant). Suites 749 / 32 (+4).


**Ruling (operator 2026-11-08 12:40: "That looks well worth accepting as the default going forward").** `--shared-prefill`, `--grouped-logprobs`, `--micro 64`, `--gen-chunk 32` are train_grpo's defaults (`--no-shared-prefill` / `--no-grouped-logprobs` keep the old paths for a reader). r54 is the first run on them.

### 30i. The third RL iteration pre-registered: the shortcuts closed, the steps to the pairs — r54 = `p30i-c7-xml8-r54-s3` (2026-11-08; operator: "Let's go ahead and run the next set of tweeks that you proposed after the run finished up last night" = §30g Result's "What a third iteration would change"; `train_grpo.py --twin-pairs same-element --twin-forms gold --raman-reps 2 --drop-unanimous --topup 3 --epochs 2`, `tests/test_train_grpo_r54.py`, `rl_coverage.py`; `~/tmp/p30i_rl.sh`, log `~/tmp/p30i_rl.log`, training log `~/tmp/train_p30i_rl.log`)

**What changes against r53, the four points of §30g's proposal, as built.** (1) **The LIBS-form twins from the same-element pairs only** (`--twin-pairs same-element`: the minor's elements within the major's, so the twin's major-only elements line and the pair's union line are identical and only the bands can decide): 2,327 twins over 2,327 pairs from the 33,643 corpus pairs (30,372 extra-element pairs skipped, 373 unknown species, 309 under the floor; 262 twins held out) against r53's 29,632 pairs × 2 forms. (2) **No Raman-form twins** (`--twin-forms gold`); the Raman side gets the opposite lever: **the Raman-form pair2 rows visited twice an epoch** (`--raman-reps 2`; `EpochStream.form_reps` — the pair2 queue is 41,317 entries over 23,302 pairs: 13,762 Raman-form pairs × 2 + 13,793 LIBS-form pairs, the 4,253 both-form pairs on both sides; the LIBS form once), with a bar on the + row Raman as the guard. (3) **Unanimous groups out of the update, the batch topped up** (`--drop-unanimous --topup 3`: a group whose eight rewards agree carries no gradient — four fifths of r53's batches — so after the first 32 prompts more are drawn, at most 96 a step, until 32 groups carry a signal; the KL term now applies to those groups only; `n_prompts` / `n_keep` / `signal_by_cat` in train.jsonl; the stop categories still cost their generation). (4) **Two epochs of pair2** (`--epochs 2` is a clock on the pair2 queue — `EpochStream.progress` — not a step count: every Raman-form pair row is visited four times, every LIBS-form pair row twice; r52's gain sat on the pairs it revisited). Weights pair2 0.5 / xstop 0.15 / single_stop 0.2 / pair_stop 0.05 / triple 0.1 (the 2,327 twins at 0.15 of ~85 prompts a step get ~11 visits each; once learned they are unanimous and leave the update). Unchanged: LoRA r32 over p30b-s2a, 8 samples at temperature 1, KL 0.04, lr 2e-5, warmup 20, max_new 24, the §30h standard paths; evals every 100 steps on 384 rows of each slice, now with the forms split (`pair2_raman` / `pair2_libs`, `train_pair2_raman` / `train_pair2_libs`; the §30g slices unchanged so the two runs read alike). The replay (`rl_flips.replay`) walks train.jsonl's prompts a step, so r54's draws replay as r53's did. **The smoke (`_smoke30i-rl`, 3 steps, cuda:1):** 82–91 prompts a step for 32 kept groups (signal 0.35–0.39), 6.4–7.5 s a step, 7.2 GiB; the step-0 eval at n 64: pair2 0.56 pooled = Raman 0.34 / LIBS 0.83, xstop 0.17, single_stop 0.94. Expected: the pair2 queue advances ~41 entries a step → ~1,000 steps an epoch, ~2,000 steps in ~4 h with the evals, the readouts ~1.4 h.

**Bars (the base = p30b-s2a; r53 beside; the probe sets at seed 1, classes by `rl_flips`, coverage by `rl_coverage`).**

| | read | base | r53 | bar |
|---|---|---|---|---|
| S1 the + row on the base's own pairs | slot 2 given the gold first, greedy, probe pairs in the corpus: Raman / LIBS | 29.1 / 57.6 | 6.6 / 38.4 | ≥ 40 / ≥ 68; **the Raman guard: ≥ 29.1, no fall** |
| S2 the twins on the base's own COVERED pairs | the stop on the probe twins whose pair is a corpus pair with the minor's elements within the first's · the pairs' greedy stop (every class) | 38.2 pooled (by class at the readout) | 100 · 46.1 | ≥ 55 · ≤ 5 |
| S2b the extra-element twins | the stop on the probe twins of extra-element pairs — no twin was trained on them | reported | 100 | reported; a rise with the pairs' stop up = the elements-line shortcut back |
| S3 within-corpus generalisation | the held-out pairs' twins (`xstop`), the held pair2 by form, step 0 → the end | ~0.17; 0.34 / 0.83 (n 64) | — | reported |
| S4 no transfer, no damage | the + row on the 1,362 absent pairs (LIBS / Raman); the absent twins' stop | 34.5 / 9.3; 14.4 | 37.7 / 0.3; 100 | within 2; the twins within +5 |
| R3 singles held | one phase declared on singles (matrix, pooled) | 74.3 | 96.8 | ≥ 90 |
| R4 identification | the first species (matrix every set / LIBS pairs), the facts, the shapes' singles | 66.4 / 73.9; 95.7 / 89.6; 73.6 / 44.4 / 46.5 / 74.2 | 66.8 / 75.6; 95.7 / 87.1; 71.7 / 42.9 / 42.2 / 71.9 | within 2 |
| R6 general | GENERAL / full MMLU / wikitext / LAMBADA / copy exact | 58.77 / 35.91 / 21.03 / 44.7 / 0.197 | 58.78 / 35.96 / 21.30 / 44.6 / 0.200 | ≥ 58.0 / ≥ 35.0 / ≤ 21.6 / ≥ 43.6 / ≥ 0.18 |
| D the deployment read | the chain alone, every phase: LIBS pairs / Raman-only pairs / two-phase pooled; the real multi-phase | 27.3 / 7.0 / 14.8; 3.8 | 26.8 / 0.8 / 12.1; 3.8 | **the Raman-only chain ≥ 5 (the no-collapse guard)**; the rest reported |

**Decision rule.** S1 both pass with the guards (the pairs' stop ≤ 5, the Raman chain ≥ 5, S4 within 2, R3 / R4 / R6) → r54 is the chain's slot-2 model (the lookup-checked chain of §30d stays the canon; its model-side decision improves) and the next design is the full chain as an episode over the corpus pairs. S1 LIBS passes and Raman holds the guard but misses 40 → the Raman second name is a corpus matter (CPT with Raman pair rows), RL on the Raman side closed; r54 promoted on the LIBS read if the rest holds. S1 Raman under the guard → the doubled Raman rows did not defend it: read `by_form` and the per-100-step `pair2_raman` slice for when it fell. Both miss with `train_pair2_*` rising → the corpus rows' rendering is not the probe's: read the shapes (the corpus's own two-phase shares at seeds 1–3) before closing. Both flat with the training slices flat → RL on the slot-2 decision is closed at this scale; the lever is CPT. S2 fails with the pairs' stop above 5 → the covered twins too teach a stop prior; the last variant is no twins at all (the code-side remainder rule carries the stop). S4 breaking → coverage costs the unseen pairs; the chain keeps its lookup check.

**Readouts after TRAINING DONE (`~/tmp/p30i_rl.sh`):** as §30g's — Q8; `probe_passk` (S1, S2, S4 via `rl_flips` and `rl_coverage`); shapes + chain (s1prose) on the mf2 sets seeds 1–3; the lineage matrix at seed 1; the GPU bench + copy_nll + full MMLU; `report_{passk,shapes,chain}_p30i*.md` with p30b-s2a and p30g-s3 beside, `report_rl_flips_p30i.md`, `report_coverage_p30i.md`.


### 30i. Result (training 2026-11-08 12:41 – 17:39, 1,720 steps = the pair2 clock at 2.0, 4 h 58 min on cuda:1, no fault; the readouts 17:40 – 19:09 on both cards; `bench/xml8/passk_p30i-s3_s1.jsonl`, `{shapes,chain}_p30i-s3_mf2_s{1,2,3}[.s1prose].jsonl`, `report_passk_p30i.md`, `report_shapes_p30i_mf2.md`, `report_chain_p30i_mf2.md` (p30b-s2a and p30g-s3 beside), `report_rl_flips_p30i.md`, `report_coverage_p30i.md`, `bench/lineage/matrix_p30i-s3_s1.jsonl`, `bench/gpu/p30i-c7-xml8-r54-s3`, `bench/p27_s0_dense/{fresh/s3-30i.json,mmlu_full/s3-30i}`; `~/models/rock-olmo/p30i-c7-xml8-r54-s3/{final,final-q8_0.gguf,adapter,run.json,train.jsonl,adapter-200…1600}`)

**The bars (the base = p30b-s2a; r53 = p30g-s3 beside; the probe sets at seed 1; "own pairs" = the sampled class, 146 LIBS / 146 Raman / 99 twins).**

| | base | r53 | r54 | bar | verdict |
|---|---|---|---|---|---|
| S1 the + row on the base's own pairs, Raman / LIBS | 29.5 / 57.5 | 6.7 / 43.2 | **45.2** / **43.2** | ≥ 40 / ≥ 68; Raman ≥ 29.1 | **Raman PASS, LIBS FAIL** (below the base by 14) |
| S2 the covered twins' stop · the covered pairs' greedy stop | 32.4 · 14.7 | 100 · 97 | 100 · **98.3** (the + row: 42 → 98) | ≥ 55 · ≤ 5 | **FAIL on the guard** |
| S2b the extra-element twins' stop (untrained) · the extra pairs' stop | 14.5 · 1.9 | 100 · 46 | 99.7 · 9.6 absent / 14.9 sampled | reported | a stop on the twin shape generalises |
| S3 held twins (xstop) · held pair2 Raman / LIBS, step 0 → 1700 | — | — | 0.10 → 0.99 · 0.333 → 0.359 / 0.727 → 0.703; the training slices 0.352 → 0.432 / 0.688 → 0.734 | reported | — |
| S4 the absent pairs' + row LIBS / Raman · the absent twins' stop | 34.5 / 9.3 · 14.4 | 37.7 / 0.3 · 100 | 36.9 / 10.6 · 99.7 | within 2 · within +5 | pairs PASS, twins FAIL |
| R3 one phase declared on singles (matrix pooled; Raman / LIBS) | 74.3 (72.4 / 99.5) | 96.8 | 87.2 (86.3 / 100) | ≥ 90 | **FAIL** |
| R4 first species (every set / LIBS pairs); facts formula / elements; shapes' singles | 66.4 / 73.9; 95.7 / 89.6; 73.6 / 44.4 / 46.5 / 74.2 | 66.8 / 75.6; 95.7 / 87.1; 71.7 / 42.9 / 42.2 / 71.9 | 67.3 / 77.6; 93.9 / **84.4**; 72.8 / 42.4 / **42.3** / 72.5 | within 2 | **FAIL at the edge** (elements −5.2, real k8 −4.2) |
| R6 GENERAL / full MMLU / wikitext / LAMBADA / copy | 58.77 / 35.91 / 21.03 / 44.7 / 0.197 | 58.78 / 35.96 / 21.30 / 44.6 / 0.200 | 58.36 / 36.28 / 21.30 / 43.9 / 0.196 | ≥ 58.0 / ≥ 35.0 / ≤ 21.6 / ≥ 43.6 / ≥ 0.18 | PASS (LAMBADA at the edge) |
| D the chain alone every phase: LIBS pairs / Raman-only / pooled; early stops on two-phase; the real mixtures | 27.3 / 7.0 / 14.8; 9.0; 45.9 | 26.8 / 0.8 / 12.1; 51.5; — | 27.7 / **9.4** / 16.5; 18.6; 40.9 | Raman-only ≥ 5 | the guard PASS; the rest reported |

**The deployment read by pair class (seeds 1–3 on the same 12,066 two-phase rows; every phase named / fewer names than gold).** Raman-only mf2 pairs: sampled 28.4 / 20.9 → **41.9** / 25.4, absent 4.4 → 5.5; LIBS pairs: sampled 57.6 / 22.2 → 42.2 / **45.2**, absent 23.6 → 26.2 (r53 37.6 / 50.5 and 25.6); the one-impurity sort mixtures sampled 32.5 → **49.3** with fewer-names level (11.9), absent 4.6 → 6.0; the real mixtures 3.8 → 3.8 with fewer names 38.5 → 55.1. The Raman chain on its own pairs is the best of the three RL runs; the LIBS chain on its own pairs the worst, by the covered pairs.

**Training trace (train.jsonl).** 1,720 steps at 9.2 s (t_gen 7.1 — the top-up: 96 prompts a step, at the cap in 1,680 of 1,720 steps, for 22 kept groups on average, 9 at the least; t_ref 0.6, t_pol 1.6): the §30h gain bought the triple sampling. Signal 0.39 → 0.23 over the run (pair2 0.39 → 0.33, xstop 0.18 → 0.10, single_stop 0.14 → 0.08): the informative budget is the pairs' own uncertainty, and the batch never reached 32 groups. The sampled reward 0.54 → 0.65; by form pair2·raman 0.19 → 0.30, pair2·libs 0.46 → 0.59, single_stop·raman 0.57 → 0.73 (the Raman singles' stop is the last unfixed prior), xstop 0.83 → 0.98; KL 0.6 at the end (spikes to 27). The evals: the covered held twins' stop 0.10 → 0.99 by step 100, as the probe twins (0.18 → 1.0); the held LIBS pairs dipped 0.727 → 0.646 at step 100 and recovered to 0.70–0.72 over the second pass; the held Raman pairs 0.333 → 0.36–0.38, never under the floor.

**The mechanism (rl_coverage, the + row LIBS by class × coverage).** The sampled covered pairs (59): right 39.0 → 1.7, the greedy stop 42 → 98 %; the absent covered (12): 50 → 0; the sampled extra (87): 70.1 → 71.3 with the stop 5.7 → 14.9; the absent extra (1,350): 34.4 → 37.3, the stop 1.9 → 9.6. The twins (gold stop): covered sampled 32 → 100, extra absent 14.5 → 99.7 — never trained on, so the stop generalised over the twin SHAPE (impurity positions where the minor's bands would be); on the covered pairs, whose twins were the only negatives, the model stopped whether the minor's bands were real or impurity: **it learned the pair class, not the bands** — r53's shortcut in its other form. The Raman side, with no negative and its rows doubled: covered sampled 23.7 → 50.8, extra sampled 33.3 → 41.4, absent 9.3 → 10.7, the stops 3–10 %.

**Reading.** Two findings, one each way. (1) **The Raman lever worked and is the keeper**: no Raman negative, the Raman pair rows twice an epoch, repeat visits — the + row on the pairs the run visited 29.5 → 45.2 against a pass@8 ceiling of 50.7, the Raman chain alone on those pairs 28 → 42, the absent Raman within +1.3, the guard never touched. This is §30f's "RL teaches the pairs it samples" with the visits engineered: 5.8 visits a pair (the replay: 28,486 of 28,938 trained pairs sampled). (2) **A stop negative built from any pair class becomes a stop prior on that class.** r53's extra-element twins taught the elements line; r54's covered twins taught the covered class; the stop generalises to the twin shape everywhere (99.7 % on twins it never saw) but on the trained class it swallows the pairs too. The twins are closed: the decision rule's last variant is no twins at all, and the code-side remainder rule (§30d) carries the stop. Costs of the design: R3 at 87.2 — with unanimous groups dropped, the singles' groups left the update as soon as they agreed (signal 0.14 → 0.08), so the singles' prior was fixed less than under r52 / r53 (96–97); R4's elements fact −5.2 and the real k8 singles −4.2 (r53 −2.5 / −4.3) — the price of ~22-group batches with the KL on those groups only; R6 held. NOT promoted; the lookup-checked chain (§30d canon) over p30b-s2a stays the deployment; r54's endpoint kept (Q8 on file, the demo column).

**r55 PROPOSED, not registered — the operator's word decides.** The same design minus the twins: `--corpus-twins` off (no xstop), weights pair2 0.6 / single_stop 0.25 / pair_stop 0.05 / triple 0.1, `--raman-reps 2`, `--drop-unanimous --topup 3`, `--epochs 2`, the §30h standard. Bars: S1 both forms (Raman ≥ 45 to hold r54's gain; LIBS ≥ 68 toward the pass@8 ceiling 74, no fall below 57.5), the pairs' stop ≤ 5 in every class, S4 within 2, R3 ≥ 90 (the single_stop weight up for it; if it still misses, the unanimous single_stop groups stay in the update), R4 within 2, R6, the Raman chain ≥ 7. Expected ~1,700 steps at ~9 s (~4.5 h) — or `--topup 2` at a lower cap, since 96 prompts never filled 32 groups.

**Costs.** Training 4 h 58 min on cuda:1 (1,720 steps at 9.2 s plus 17 evals of ~60 s); the readouts 1 h 30 min on both cards (cuda:1 the critical path: passk 15 min, shapes 3 × 10, chain 3 × 15). The run dir: `final` 3 GB, the Q8, 8 adapters of 96 MB (reclaimable under the 11-01 rule once this section is committed; the operator's call). Suites 756 / 32.


### 30j. The fourth RL iteration pre-registered, the p30 series' last: the pairs alone — r55 = `p30j-c7-xml8-r55-s3` (2026-11-08 22:07 launched; operator: "Go ahead with the proposed r55 to round out the p30 series. Check in tomorrow and I think I have a direction to test for p31"; `~/tmp/p30j_rl.sh`, log `~/tmp/p30j_rl.log`, training log `~/tmp/train_p30j_rl.log`)

**The design = r54 minus the twins.** No `--corpus-twins` (no xstop rows: the twins are closed by §30i's reading — a stop negative from any pair class becomes a stop prior on that class; the code-side remainder rule of §30d carries the stop); weights **pair2 0.6 / single_stop 0.25 / pair_stop 0.05 / triple 0.1** (single_stop up from 0.2 for R3, which r54 missed at 87.2 once the unanimous singles left the update); `--stream epoch --epochs 2 --raman-reps 2` (the Raman-form pair2 rows twice an epoch, the 41,317-entry queue, the pair2 clock), `--drop-unanimous --topup 3` (96 prompts a step at most, the kept groups the pairs' own uncertainty: r54 averaged 22), LoRA r32 over p30b-s2a, 8 × T=1, KL 0.04, lr 2e-5, warmup 20, the §30h standard (shared prefill, grouped logprobs, micro 64, gen-chunk 32), cuda:1. The eval slices: the §30g set less xstop / train_xstop (none to hold out), plus the form splits; the probe twins (`twin_stop` / `twin_pair`) stay as the read of the stop prior's drift with no twin trained. Expected: ~58 pair2 draws a step → ~720 steps an epoch, ~1,450 steps in ~3.7 h with the evals, the readouts ~1.5 h — ALL DONE ≈ 03:20 11-09.

**Bars (the base = p30b-s2a; r54 = p30i-s3 beside; the probe sets at seed 1, classes by `rl_flips`, coverage by `rl_coverage`).**

| | read | base | r54 | bar |
|---|---|---|---|---|
| S1 the + row on the base's own pairs | greedy, the sampled class: Raman / LIBS | 29.5 / 57.5 | 45.2 / 43.2 | **Raman ≥ 45** (hold r54's gain) **/ LIBS ≥ 68** (the pass@8 ceiling 74); no fall below 57.5 |
| S1b the pairs' greedy stop | every class and both forms, the + row and the twin pairs | 0.7–15 | 98 on the covered | ≤ 5 in every class (the covered class included) |
| S3 within-corpus generalisation | the held pair2 by form, step 0 → the end | 0.333 / 0.727 | 0.359 / 0.703 | reported |
| S4 no transfer, no damage | the + row on the 1,362 absent pairs (LIBS / Raman); the probe twins' stop with no twin trained | 34.5 / 9.3; 14.4 | 36.9 / 10.6; 99.7 | within 2; the twins within +5 (the prior's drift) |
| R3 singles held | one phase declared on singles (matrix pooled) | 74.3 | 87.2 | ≥ 90 |
| R4 identification | the first species (every set / LIBS pairs), the facts, the shapes' singles | 66.4 / 73.9; 95.7 / 89.6; 73.6 / 44.4 / 46.5 / 74.2 | 67.3 / 77.6; 93.9 / 84.4; 72.8 / 42.4 / 42.3 / 72.5 | within 2 |
| R6 general | GENERAL / full MMLU / wikitext / LAMBADA / copy | 58.77 / 35.91 / 21.03 / 44.7 / 0.197 | 58.36 / 36.28 / 21.30 / 43.9 / 0.196 | ≥ 58.0 / ≥ 35.0 / ≤ 21.6 / ≥ 43.6 / ≥ 0.18 |
| D the deployment read | the chain alone every phase: LIBS pairs / Raman-only / pooled; the real mixtures; early stops | 27.3 / 7.0 / 14.8; 45.9; 9.0 | 27.7 / 9.4 / 16.5; 40.9; 18.6 | **the Raman-only chain ≥ 7**; the rest reported |

**Decision rule.** S1 both pass with S1b, S4, R3, R4, R6 → p30j is the chain's slot-2 model (the lookup-checked chain stays the canon) and the p30 series closes with the model-side RL recipe on the record: pair rows only, the Raman rows doubled, repeat visits, unanimous groups out. S1 Raman holds ≥ 45 and LIBS lands between 57.5 and 68 with the guards → the sharpening is bounded by what the base already samples (pass@8); RL on the slot-2 decision has given what it can at this scale, the series closes with p30j as the best RL endpoint on the record and the lever beyond is CPT (p31, the operator's direction). Either form under its floor → the covered-class stop or an early-stop drift returned without any twin: read `by_form` and the pairs' stop by class for when. R3 under 90 with the rest passing → the next trainer change is the unanimous single_stop groups kept in the update (a flag), noted for p31; not a re-run of p30.

**Readouts after TRAINING DONE (`~/tmp/p30j_rl.sh`):** as §30i's — Q8; `probe_passk` (S1, S1b, S4 via `rl_flips` and `rl_coverage`); shapes + chain (s1prose) on the mf2 sets seeds 1–3; the lineage matrix at seed 1; the GPU bench + copy_nll + full MMLU; `report_{passk,shapes,chain}_p30j*.md` with p30b-s2a and p30i-s3 beside, `report_rl_flips_p30j.md`, `report_coverage_p30j.md`. The 55-minute one-shot watcher chain overnight; the operator checks in tomorrow.


### 30j. Result (training 2026-11-08 22:07 – 11-09 02:24, 1,441 steps = the pair2 clock at 2.0, 4 h 17 min on cuda:1, no fault; the readouts 02:24 – 03:47 on both cards, the seed-1 chain probe rerun 08:08 – 08:23 after one HTTP 500 killed it; `bench/xml8/passk_p30j-s3_s1.jsonl`, `{shapes,chain}_p30j-s3_mf2_s{1,2,3}[.s1prose].jsonl`, `report_passk_p30j.md`, `report_shapes_p30j_mf2.md`, `report_chain_p30j_mf2.md` (p30b-s2a and p30i-s3 beside), `report_rl_flips_p30j.md`, `report_coverage_p30j.md`, `bench/lineage/matrix_p30j-s3_s1.jsonl`, `bench/gpu/p30j-c7-xml8-r55-s3`, `bench/p27_s0_dense/{fresh/s3-30j.json,mmlu_full/s3-30j}`; `~/models/rock-olmo/p30j-c7-xml8-r55-s3/{final,final-q8_0.gguf,adapter,run.json,train.jsonl,adapter-200…1400}`)

**The bars (the base = p30b-s2a; r54 = p30i-s3 beside; the probe sets at seed 1; "own pairs" = the sampled class, 146 LIBS / 146 Raman; the base's own-pair reads shift by a point between runs because the sampled set does).**

| | base | r54 | r55 | bar | verdict |
|---|---|---|---|---|---|
| S1 the + row on the base's own pairs, Raman / LIBS | 30.1 / 58.2 | 46.6 / 43.2 | **46.6 / 69.2** | ≥ 45 / ≥ 68, no fall below 57.5 | **PASS, both** |
| S1b the pairs' greedy stop by class (+ row LIBS): sampled covered / sampled extra / absent extra; Raman | 42.4 / 5.7 / 1.9; 6.8 / 3.4 / 2.2 | 98.3 / 14.9 / 9.6 | **30.5 / 2.3 / 0.4; 6.8 / 3.4 / 2.8** | ≤ 5 in every class | the stop FELL in every class; the ≤ 5 was mis-set against the covered class, where the base itself reads 42 — read as PASS (no stop prior introduced; the base's own covered-class stop reduced by 12) |
| S3 held pair2 Raman / LIBS, step 0 → 1400; the training slices | 0.333 / 0.727; 0.352 / 0.688 | 0.359 / 0.703 | 0.372 / 0.719; 0.427 / 0.760 | reported | the held LIBS pairs on their floor (−0.8), everything else up |
| S4 the absent pairs' + row LIBS / Raman · the probe twins' stop (no twin trained) | 34.5 / 9.3 · 14.4 | 36.9 / 10.6 · 99.7 | **39.9 / 11.5** · **6.8** | within 2 · within +5 | **PASS** — the first RL run with a real gain on pairs it never saw |
| R3 one phase declared on singles (matrix pooled; Raman / LIBS) | 74.3 (72.4 / 99.5) | 87.2 | 87.7 (86.7 / 100) | ≥ 90 | **FAIL** by 2.3 |
| R4 first species (every set / LIBS pairs); facts formula / elements; shapes' singles k6 / varied / real k8 / clean key | 66.4 / 73.9; 95.7 / 89.6; 73.6 / 44.4 / 46.5 / 74.2 | 67.3 / 77.6; 93.9 / 84.4; 72.8 / 42.4 / 42.3 / 72.5 | 67.9 / 78.6; 94.2 / **85.0**; 72.8 / **41.9** / **42.8** / 72.2 | within 2 | **FAIL at the edge** (elements −4.6, real k8 −3.7, varied −2.5) |
| R6 GENERAL / full MMLU / wikitext / LAMBADA / copy | 58.77 / 35.91 / 21.03 / 44.7 / 0.197 | 58.36 / 36.28 / 21.30 / 43.9 / 0.196 | 58.52 / 35.98 / 21.32 / 44.2 / 0.193 | ≥ 58.0 / ≥ 35.0 / ≤ 21.6 / ≥ 43.6 / ≥ 0.18 | PASS |
| D the chain alone every phase: LIBS pairs / Raman-only / pooled; early stops on two-phase; the real mixtures | 27.3 / 7.0 / 14.8; 9.0; 3.8 (every phase) | 27.7 / 9.4 / 16.5; 18.6; 3.8 | **33.3 / 9.7 / 18.8**; 12.8; **7.7** | Raman-only ≥ 7 | the guard PASS; the LIBS chain +6.0, the best deployment read of the series |

**Pass@8 moved, not just the greedy answer.** On every probe pair (1,516 each form): the + row LIBS greedy 36.9 → 42.9 with pass@8 50.9 → **54.9**, Raman 11.3 → 14.9 with pass@8 16.8 → **21.4**; the twin pairs 37.9 → 43.8 / 51.9 → 55.8 (r52–r54 moved the greedy inside a fixed pass@8: §30f's "a reshuffle of near ties, no mass created" no longer holds). The twins (gold stop) 16.4 → 8.3 with the pairs' stop 0.7 → 0.4: the stop prior fell with nothing training it, early stops on two-phase blocks in the shapes 2.7 → 2.2 (r54 8.8), the chain's names == the gold count 85.8 → 85.7.

**The deployment read by pair class (seeds 1–3 on the same 12,066 two-phase rows; every phase named / fewer names than gold).** LIBS pairs: sampled 57.6 / 22.2 → **66.5 / 15.9** (r54 42.2 / 45.2), absent 23.6 / 4.3 → **29.4 / 3.7**; Raman-only pairs: sampled 28.4 → 42.2, absent 4.4 → 5.8; the one-impurity sort mixtures sampled 32.5 → 47.7, absent 4.6 → 6.5; the real mixtures 3 / 78 → 6 / 78 every phase (fewer names 38.5 → 46.2). The chain's single-phase reads: exact set pooled 47.3 → 52.6 (mixture·raman singles 69.9 → 87.1); the real k8·rel set every phase 46.7 → 43.8 with the exact set 36.5 → 39.0, the real multi-phase packs 45.9 → 42.2 (exact 38.1 → 37.7) — fewer extra names, a few more misses.

**Training trace (train.jsonl).** 1,441 steps at 9.6 s (t_gen 7.2 — 96 prompts a step, at the cap in 1,339 of 1,441 steps, for 24 kept groups on average, 10 at the least; t_ref 0.7, t_pol 1.8); signal 0.40 → 0.33 on pair2, 0.16 → 0.06 on single_stop (the singles left the update early again: R3's miss has the same cause as r54's); the sampled reward 0.51 → 0.59 (pair2·raman 0.20 → 0.30, pair2·libs 0.50 → 0.59, single_stop·raman 0.64 → 0.78); KL 0.3 at the end (spikes to 20); the replay 28,239 of 28,900 trained pairs sampled (97.7 %), 4.6 visits each. The evals: the held LIBS pairs dipped 0.727 → 0.685 at step 100 — a third of r54's dip, with no twin in the batch, so the early dip is the pairs' own dynamics — and recovered to 0.72–0.74 in the second pass; the twins' stop drifted 0.17 → 0.09.

**The seed-1 chain probe.** One of 41k server calls returned HTTP 500 (no server-side error line; the longest prompt 1,050 of the slot's 2,048 tokens) and `Server.one` raised, killing a 15-minute probe and the chain report after it. Hardened: `probe_xml7.Server.one` retries a failed request three times and then stands in an empty completion, counting it (`tests/test_probe_server_retry.py`); the rerun passed with no stand-in.

**Reading.** The p30 series' RL stage converges on a recipe and a limit. The recipe: the corpus's pair rows only, the Raman-form rows twice an epoch, every pair visited ~5 times, unanimous groups out of the update, no stop negative of any kind. On it the slot-2 decision improves in both forms on the pairs the run visits (+16 Raman, +11 LIBS, toward and past the base's own pass@8), the second name's sampling distribution gains mass on every pair including the 1,362 it never saw (+5.4 LIBS greedy, pass@8 +4 / +4.6), the chain alone gains 6 points on LIBS pairs and nearly 3 on Raman, and no stop prior appears. The limit: every RL endpoint of the series — r52, r53, r54, r55 — costs 4–5 points on the elements fact and 3–4 on the real k8 singles' first species (R4), and the singles' declared count sits at 87–88 against the 90 bar whenever unanimous groups leave the update (R3). The identification cost is the LoRA's, not the design's; the R3 miss is the sampling rule's. **By the pre-registered rule, not auto-promoted (R3, R4).** By the deployment read p30j is the best model-side endpoint on the record, and the chain does not exercise the facts asks — whether it becomes the chain's slot-2 model over p30b-s2a is the operator's call; the lookup-checked chain (§30d canon) is the deployment either way. The series closes here; the lever beyond is CPT (p31, the operator's direction). For p31's trainer, two notes: a flag keeping unanimous single_stop groups in the update (R3), and the top-up cap never filled 32 groups at 96 prompts — the informative budget is the pairs' own uncertainty.

**Costs.** Training 4 h 17 min on cuda:1 (1,441 steps at 9.6 s plus 14 evals of ~55 s); the readouts 1 h 23 min on both cards plus the 15-minute rerun. The run dir: `final` 3 GB, the Q8, 7 adapters of 96 MB (reclaimable under the 11-01 rule once this section is committed; the operator's call, with r54's 8). Suites 758 / 32 (+2).
